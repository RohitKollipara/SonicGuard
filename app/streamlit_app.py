"""Demo app:  streamlit run app/streamlit_app.py"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config as C
from src.data import get_split
from src.features import load_audio
from src.score import Scorer

st.set_page_config(page_title="SonicGuard", page_icon="🎧", layout="wide")


@st.cache_resource
def get_scorer(path):
    return Scorer(path)


def parse_ckpt(p: Path):
    body = p.stem.removeprefix("ae_")
    machine, mid = body.rsplit("_id_", 1)
    return machine, "id_" + mid


st.title("🎧 SonicGuard")
st.caption("Early-warning acoustic anomaly detection. Learns what a healthy machine sounds like, "
           "flags sounds that don't fit. Runs fully offline on a CPU.")

ckpts = sorted(C.MODELS_DIR.glob("ae_*.pt"))
if not ckpts:
    st.warning("No trained model in models/. Run `python -m src.train --machine <m> --id <id>` first.")
    st.stop()

ckpt = st.sidebar.selectbox("Model", ckpts, format_func=lambda p: p.stem)
scorer = get_scorer(ckpt)
default_thr = float(scorer.threshold)
threshold = st.sidebar.slider("Alert threshold", 0.0, default_thr * 5, default_thr,
                              step=max(default_thr / 50, 1e-4))
st.sidebar.caption(f"Default threshold from training clips: {default_thr:.4f}")

tab_detect, tab_results, tab_robust, tab_edge = st.tabs(["Detect", "Results", "Robustness", "Edge"])

# ---------------------------------------------------------------- Detect
with tab_detect:
    modes = ["Sample clip", "Upload wav"] + (["Record"] if hasattr(st, "audio_input") else [])
    mode = st.radio("Audio source", modes, horizontal=True)
    audio_path, audio_bytes, note = None, None, ""

    if mode == "Sample clip":
        machine, mid = parse_ckpt(ckpt)
        try:
            _, test_paths, labels = get_split(machine, mid)
            normal = [p for p, l in zip(test_paths, labels) if l == 0][:8]
            abnormal = [p for p, l in zip(test_paths, labels) if l == 1][:8]
            options = {f"normal #{i + 1}": p for i, p in enumerate(normal)}
            options.update({f"abnormal #{i + 1}": p for i, p in enumerate(abnormal)})
            choice = st.selectbox("Held-out test clip (never seen in training)", list(options))
            audio_path = options[choice]
            note = f"Ground truth for this clip: **{choice.split()[0]}**"
        except Exception as e:
            st.info(f"No sample clips available for this model ({e}).")
    elif mode == "Upload wav":
        up = st.file_uploader("Upload a machine sound (.wav)", type=["wav"])
        if up:
            audio_bytes = up.getvalue()
    else:
        rec = st.audio_input("Record machine sound")
        if rec:
            audio_bytes = rec.getvalue()

    if audio_bytes is not None:
        C.RESULTS_DIR.mkdir(exist_ok=True)
        audio_path = C.RESULTS_DIR / "_input.wav"
        audio_path.write_bytes(audio_bytes)

    if audio_path is not None:
        t0 = time.perf_counter()
        y = load_audio(audio_path)
        score, mel, emap, frame_scores = scorer.score_audio(y)
        ms = (time.perf_counter() - t0) * 1000
        is_anom = score > threshold

        if is_anom:
            st.error(f"⚠️ ANOMALY DETECTED: score {score:.4f} is {score / threshold:.1f}x the threshold")
        else:
            st.success(f"✅ Sounds normal: score {score:.4f} (threshold {threshold:.4f})")
        if note:
            st.caption(note)

        c1, c2, c3 = st.columns(3)
        c1.metric("Anomaly score", f"{score:.4f}")
        c2.metric("Processing time", f"{ms:.0f} ms")
        band = int(emap.mean(axis=1).argmax())
        freqs = librosa.mel_frequencies(n_mels=C.N_MELS, fmin=0, fmax=C.SR / 2)
        c3.metric("Most unusual band", f"~{freqs[band]:.0f} Hz")
        st.progress(min(score / (threshold * 2), 1.0), text="Severity (full bar = 2x threshold)")
        st.audio(str(audio_path))

        fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
        ax[0].imshow(mel, origin="lower", aspect="auto"); ax[0].set_title("Log-mel spectrogram")
        ax[1].imshow(emap, origin="lower", aspect="auto", cmap="magma"); ax[1].set_title("Where it sounds unusual")
        ax[2].plot(frame_scores); ax[2].axhline(threshold, color="r", ls="--"); ax[2].set_title("Score over time")
        for a in ax[:2]:
            a.set_xlabel("Time frame"); a.set_ylabel("Mel band")
        st.pyplot(fig)

# ---------------------------------------------------------------- Results
with tab_results:
    rows = []
    for f in sorted(C.RESULTS_DIR.glob("metrics_*.json")):
        r = json.loads(f.read_text())
        rows.append({
            "machine": r["machine"], "train id": r["train_id"], "test id": r["test_id"],
            "clips": r["n_test_clips"],
            "Autoencoder AUC": round(r["autoencoder"]["roc_auc"], 4),
            "Baseline AUC": round(r["baseline_mfcc_isolation_forest"]["roc_auc"], 4),
            "Autoencoder pAUC": round(r["autoencoder"]["pauc_0.1"], 4),
            "Baseline pAUC": round(r["baseline_mfcc_isolation_forest"]["pauc_0.1"], 4),
        })
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        same = df[df["train id"] == df["test id"]].set_index("train id")[["Autoencoder AUC", "Baseline AUC"]]
        if len(same):
            st.bar_chart(same)
        st.caption("Trained on normal sounds only. Test set = all abnormal clips + an equal number of held-out normal clips.")
    else:
        st.info("Run `python -m src.evaluate` (or `src.run_all`) to see results here.")

# ---------------------------------------------------------------- Robustness
with tab_robust:
    files = sorted(C.RESULTS_DIR.glob("robustness_*.json"))
    if files:
        sel = st.selectbox("Run", files, format_func=lambda p: p.stem)
        r = json.loads(sel.read_text())
        df = pd.DataFrame({
            "Autoencoder": [v["autoencoder_roc_auc"] for v in r.values()],
            "Baseline": [v["baseline_roc_auc"] for v in r.values()],
        }, index=list(r.keys()))
        st.line_chart(df)
        st.dataframe(df.round(4), use_container_width=True)
        st.caption("Extra white noise added to test clips at the given SNR. 'clean' = dataset as-is.")
    else:
        st.info("Run `python -m src.noise_test --machine <m> --id <id>`.")

# ---------------------------------------------------------------- Edge
with tab_edge:
    files = sorted(C.RESULTS_DIR.glob("edge_*.json"))
    if files:
        sel = st.selectbox("Run", files, format_func=lambda p: p.stem, key="edge_sel")
        r = json.loads(sel.read_text())
        a, b, c = st.columns(3)
        a.metric("Parameters", f"{r['parameters']:,}")
        b.metric("ONNX fp32", f"{r['onnx_fp32_kb']} KB")
        c.metric("ONNX int8", f"{r['onnx_int8_kb']} KB")
        d, e, f2 = st.columns(3)
        d.metric("Latency fp32 (1 thread)", f"{r['model_latency_ms_per_10s_clip_fp32_1thread']} ms")
        e.metric("Latency int8 (1 thread)", f"{r['model_latency_ms_per_10s_clip_int8_1thread']} ms")
        f2.metric("Feature extraction", f"{r['feature_extraction_ms_per_10s_clip']} ms")
        st.caption(r["note"])
    else:
        st.info("Run `python -m src.export --machine <m> --id <id>`.")