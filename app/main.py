"""FastAPI backend bridge for SonicGuard.

Replaces app/streamlit_app.py by serving the custom HTML/CSS/JS dashboard
(index.html) and exposing real PyTorch inference endpoints over HTTP.

Run:
    pip install fastapi uvicorn python-multipart
    uvicorn app.main:app --reload --port 8000
Then open:
    http://127.0.0.1:8000
"""
import csv
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from src import config as C
from src.features import load_audio
from src.score import Scorer

app = FastAPI(title="SonicGuard API", version="1.0.0")

# Allow local browser previews (file:// or different ports) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache loaded Scorer instances in memory for fast repeated inference
_SCORER_CACHE: Dict[str, Scorer] = {}


def get_scorer(model_name: str) -> Scorer:
    """Load and cache a Scorer checkpoint from models/<model_name>.pt."""
    ckpt_name = model_name if model_name.endswith(".pt") else f"{model_name}.pt"
    ckpt_path = C.MODELS_DIR / ckpt_name
    if not ckpt_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Checkpoint not found: {ckpt_path}. Run python -m src.train first.",
        )
    if ckpt_name not in _SCORER_CACHE:
        _SCORER_CACHE[ckpt_name] = Scorer(ckpt_path)
    return _SCORER_CACHE[ckpt_name]


def classify_machinery_state(score: float, threshold: float, emap: np.ndarray) -> Dict[str, str]:
    """Heuristic fault vs. broadband noise classifier based on reconstruction error map."""
    ratio = score / max(threshold, 1e-6)
    # Peak-to-mean ratio across frequency bands separates localized faults from flat noise
    band_means = emap.mean(axis=1)
    peak_to_mean = float(band_means.max() / (band_means.mean() + 1e-6))

    if ratio <= 1.0:
        return {
            "status": "Normal",
            "diagnosis": "Healthy baseline operation. Reconstruction error stays within trained limits.",
            "action": "Continue routine monitoring.",
        }
    if peak_to_mean >= 2.2:
        return {
            "status": "Fault",
            "diagnosis": "Localized spectral anomaly detected (e.g., bearing wear, looseness, or tonal fault).",
            "action": "Schedule mechanical inspection on the highlighted frequency band.",
        }
    return {
        "status": "Noise / Warning",
        "diagnosis": "Broadband error elevation across many Mel bands (likely factory noise or SNR drop).",
        "action": "Verify sensor mounting and check ambient noise level before raising an alert.",
    }


def dominant_band_hz(emap: np.ndarray, sr: int = C.SR, n_mels: int = C.N_MELS) -> int:
    """Convert the highest-error Mel band index into an approximate center frequency (Hz)."""
    band_idx = int(np.argmax(emap.mean(axis=1)))
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2.0)
    return int(round(float(mel_freqs[band_idx])))


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """Serve the standalone SonicGuard 4-panel HTML dashboard."""
    index_path = C.ROOT / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in project root.")
    return FileResponse(index_path)


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    """List available PyTorch autoencoder checkpoints in models/."""
    C.MODELS_DIR.mkdir(exist_ok=True)
    ckpts = sorted(p.stem for p in C.MODELS_DIR.glob("ae_*.pt"))
    return {"models": ckpts, "default": ckpts[0] if ckpts else None}


@app.post("/api/score")
async def score_wav(
    file: UploadFile = File(...),
    model: str = Form("ae_synthetic_fan_id_00"),
    threshold: float = Form(None),
    pre_emphasis: float = Form(0.0),
) -> Dict[str, Any]:
    """Score an uploaded .wav file using the selected trained SonicGuard model."""
    scorer = get_scorer(model)

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        t0 = time.perf_counter()
        y = load_audio(tmp_path)
        if pre_emphasis and 0.0 < pre_emphasis < 1.0:
            y = librosa.effects.preemphasis(y, coef=float(pre_emphasis))

        clip_score, mel, emap, frame_scores = scorer.score_audio(y)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tmp_path.unlink(missing_ok=True)

    used_thr = float(threshold) if threshold is not None else float(scorer.threshold)
    dom_hz = dominant_band_hz(emap, sr=C.SR, n_mels=C.N_MELS)
    diag = classify_machinery_state(clip_score, used_thr, emap)

    return {
        "model": model,
        "filename": file.filename,
        "score": round(float(clip_score), 4),
        "threshold": round(used_thr, 4),
        "default_threshold": round(float(scorer.threshold), 4),
        "processing_ms": round(elapsed_ms, 1),
        "dominant_hz": dom_hz,
        "is_anomaly": clip_score > used_thr,
        "status": diag["status"],
        "diagnosis": diag["diagnosis"],
        "action": diag["action"],
        "frame_scores": [round(float(v), 4) for v in frame_scores],
        "mel": np.round(mel, 2).tolist(),
        "emap": np.round(emap, 4).tolist(),
    }


@app.get("/api/results")
def get_results() -> Dict[str, Any]:
    """Return all saved metrics, robustness, and edge JSON files from results/."""
    C.RESULTS_DIR.mkdir(exist_ok=True)
    metrics, robustness, edge = [], {}, {}

    for p in sorted(C.RESULTS_DIR.glob("metrics_*.json")):
        metrics.append(json.loads(p.read_text()))
    for p in sorted(C.RESULTS_DIR.glob("robustness_*.json")):
        robustness[p.stem.replace("robustness_", "")] = json.loads(p.read_text())
    for p in sorted(C.RESULTS_DIR.glob("edge_*.json")):
        edge[p.stem.replace("edge_", "")] = json.loads(p.read_text())

    return {"metrics": metrics, "robustness": robustness, "edge": edge}


@app.get("/api/report")
def export_report(format: str = "csv"):
    """Generate an automated CSV or JSON report from all measured results."""
    data = get_results()
    if format.lower() == "json":
        return JSONResponse(content=data)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["machine", "train_id", "test_id", "n_test_clips", "ae_roc_auc", "ae_pauc_0.1", "bl_roc_auc", "bl_pauc_0.1"])
    for m in data["metrics"]:
        ae = m.get("autoencoder", {})
        bl = m.get("baseline_mfcc_isolation_forest", {})
        writer.writerow([
            m.get("machine"),
            m.get("train_id"),
            m.get("test_id"),
            m.get("n_test_clips"),
            round(ae.get("roc_auc", 0.0), 4),
            round(ae.get("pauc_0.1", 0.0), 4),
            round(bl.get("roc_auc", 0.0), 4),
            round(bl.get("pauc_0.1", 0.0), 4),
        ])

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sonicguard_automated_report.csv"},
    )

from pydantic import BaseModel

class ScorePathRequest(BaseModel):
    path: str
    model: str = "ae_fan_id_00"
    threshold: float | None = None
    pre_emphasis: float = 0.0


@app.get("/api/dataset")
def list_dataset_clips(machine: str = "fan", id: str = "id_00") -> Dict[str, Any]:
    """List available normal and abnormal .wav clips under data/<machine>/<id>/."""
    base = (C.DATA_DIR / machine / id).resolve()
    data_root = C.DATA_DIR.resolve()
    if not str(base).startswith(str(data_root)) or not base.exists():
        return {"machine": machine, "id": id, "normal": [], "abnormal": []}

    def rel_list(sub: str) -> List[str]:
        d = base / sub
        if not d.exists():
            return []
        return [str(p.relative_to(data_root)).replace("\\", "/") for p in sorted(d.glob("*.wav"))]

    return {
        "machine": machine,
        "id": id,
        "normal": rel_list("normal"),
        "abnormal": rel_list("abnormal"),
    }


@app.post("/api/score_path")
def score_path(req: ScorePathRequest) -> Dict[str, Any]:
    """Score a .wav clip directly from the local data/ directory."""
    data_root = C.DATA_DIR.resolve()
    target = (data_root / req.path).resolve()
    if not str(target).startswith(str(data_root)) or not target.exists():
        raise HTTPException(status_code=404, detail=f"Audio clip not found: {req.path}")

    scorer = get_scorer(req.model)
    t0 = time.perf_counter()
    y = load_audio(target)
    if req.pre_emphasis and 0.0 < req.pre_emphasis < 1.0:
        y = librosa.effects.preemphasis(y, coef=float(req.pre_emphasis))

    clip_score, mel, emap, frame_scores = scorer.score_audio(y)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    used_thr = float(req.threshold) if req.threshold is not None else float(scorer.threshold)
    dom_hz = dominant_band_hz(emap, sr=C.SR, n_mels=C.N_MELS)
    diag = classify_machinery_state(clip_score, used_thr, emap)

    return {
        "model": req.model,
        "filename": target.name,
        "path": req.path,
        "score": round(float(clip_score), 4),
        "threshold": round(used_thr, 4),
        "default_threshold": round(float(scorer.threshold), 4),
        "processing_ms": round(elapsed_ms, 1),
        "dominant_hz": dom_hz,
        "is_anomaly": clip_score > used_thr,
        "status": diag["status"],
        "diagnosis": diag["diagnosis"],
        "action": diag["action"],
        "frame_scores": [round(float(v), 4) for v in frame_scores],
        "mel": np.round(mel, 2).tolist(),
        "emap": np.round(emap, 4).tolist(),
    }
