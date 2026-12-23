# SonicGuard: edge-optimized acoustic anomaly detection for machinery

Learns what a healthy machine sounds like (from normal audio only) and flags sounds that don't fit.
Small model, runs offline on a laptop CPU; built for the AicuXora 2027 AI/ML round (PS-04).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset (MIMII)
Download ONE machine type (e.g. fan) at one noise level from the MIMII dataset (Zenodo) and unzip it into `data/` so you have:
```
data/fan/id_00/normal/*.wav
data/fan/id_00/abnormal/*.wav
```
No dataset yet? Test the pipeline on fake data first:
```bash
python scripts/make_synthetic_data.py      # creates data/synthetic_fan/id_00/...
```

## Run
```bash
python -m src.train    --machine fan --id id_00
python -m src.evaluate --machine fan --id id_00          # AE vs MFCC+IsolationForest baseline
python -m src.export   --machine fan --id id_00          # ONNX, int8, size + latency
streamlit run app/streamlit_app.py
pytest -q tests
```
Use `--machine synthetic_fan` to try everything on the fake data.

## Layout
- `src/config.py` all settings
- `src/features.py` audio -> log-mel -> stacked frames; MFCC stats for the baseline
- `src/data.py` dataset layout and train/test split
- `src/model.py` small dense autoencoder
- `src/train.py`, `src/evaluate.py`, `src/export.py`, `src/score.py`
- `src/baseline.py` MFCC + Isolation Forest comparison
- `app/streamlit_app.py` demo app
- `results/` metrics JSON files written by evaluate/export
- `docs/` BRD, PPT, architecture diagram (to be added)

## Results
Fill in from `results/*.json` after running. Report only what you measured.
