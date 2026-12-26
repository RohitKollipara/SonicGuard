# SonicGuard — Edge-Optimized Acoustic Anomaly Detection for Machinery

**AICUXORA 2027 (AI/ML Domain — PS-04)**

SonicGuard is an offline, edge-optimized early-warning acoustic anomaly detection system for industrial machinery. Trained **exclusively on normal machine sounds** (unsupervised / one-class), it learns a compact acoustic baseline of healthy operation and flags abnormal vibrations, tonal faults, and bearing wear in real time—without requiring labeled failure data or cloud connectivity.

---

## Key Features

- **Unsupervised Normal-Only Training:** Learns healthy sound profiles from normal audio clips alone; no fault samples are needed during training.
- **Ultra-Compact Edge Model:** Symmetric BatchNorm Dense Autoencoder (`100,808` parameters) quantized to **113.9 KB INT8 ONNX** with `2.11 ms` inference per 10-second clip on a single CPU thread.
- **Explainable Diagnostics:** Generates time-aligned **Log-Mel Spectrograms**, **Reconstruction Error Heatmaps** (pinpointing which frequency band sounds unusual), and **Per-Frame Anomaly Timelines**.
- **Noise-Robust Scoring:** Uses steady-state mean frame MSE blended with top-8 Mel-band error (`0.7 × mean_frame + 0.3 × top_bands`) to suppress transient factory noise spikes.
- **Interactive FastAPI Telemetry Dashboard:** Multi-view HTML/CSS/JS interface supporting live `.wav` uploads, direct dataset clip scanning, dynamic model switching, threshold tuning, benchmark charts, and CSV/PDF reporting.

---

## System Architecture

```text
16 kHz Audio (.wav / Mic)
        │
        ▼
Mono Channel Extraction + Log-Mel Spectrogram (64 Mel bins, n_fft=1024, hop=512)
        │
        ▼
Context Frame Stacking (5 consecutive frames → 320-dim vectors) + Z-Score Normalization
        │
        ▼
BatchNorm Dense Autoencoder (320 → 128 → 64 → 8 → 64 → 128 → 320) [100,808 params | 113.9 KB INT8 ONNX]
        │
        ▼
MSE Reconstruction Error → Clip Anomaly Score + 64×T Error Heatmap + Dominant Fault Band (Hz)
        │
        ▼
FastAPI Backend (app/api.py) ──► SonicGuard Dashboard (index.html)
```

---

## Dataset (MIMII)

Evaluated on the public **MIMII (Malfunctioning Industrial Machine Investigation and Inspection)** Fan dataset (16 kHz, 8-channel audio; channel 0 extracted) across two noise conditions:

- **Standard Industrial (`0 dB` SNR):** `data/fan_0db/`
- **Extreme-Noise Stress Test (`-6 dB` SNR):** `data/fan/` (background factory noise is 4× louder in power than the fan)

Expected folder layout:

```text
data/
├── fan_0db/
│   ├── id_00/{normal,abnormal}/*.wav
│   ├── id_02/{normal,abnormal}/*.wav
│   ├── id_04/{normal,abnormal}/*.wav
│   └── id_06/{normal,abnormal}/*.wav
└── fan/
    ├── id_00/{normal,abnormal}/*.wav
    ├── id_02/{normal,abnormal}/*.wav
    ├── id_04/{normal,abnormal}/*.wav
    └── id_06/{normal,abnormal}/*.wav
```

*Train/Test Split per ID:* All abnormal clips + an equal number of held-out normal clips form the balanced test set; all remaining normal clips are used for training (90% train / 10% validation).

---

## Measured Results

All metrics below were measured locally on held-out test clips and compared against an **MFCC (mean + std) + Isolation Forest** baseline (`n_estimators=200`).

### 1. Standard Industrial Benchmark — MIMII `0 dB` Fan (`2,950` test clips)

| Machine ID        |      Test Clips | Autoencoder ROC-AUC | Autoencoder pAUC (0.1) | Baseline ROC-AUC | Baseline pAUC (0.1) |          AUC Gain |
| ----------------- | --------------: | ------------------: | ---------------------: | ---------------: | ------------------: | ----------------: |
| `id_00`         |             814 |              0.6277 |                 0.5086 |           0.6269 |              0.5050 |           +0.0008 |
| `id_02`         |             718 |    **0.9469** |                 0.7713 |           0.7989 |              0.6047 |           +0.1480 |
| `id_04`         |             696 |    **0.8670** |                 0.6407 |           0.6776 |              0.5249 |           +0.1894 |
| `id_06`         |             722 |    **0.9904** |       **0.9494** |           0.8185 |              0.6138 |           +0.1719 |
| **Average** | **2,950** |    **0.8580** |       **0.7175** | **0.7305** |    **0.5621** | **+0.1275** |

### 2. Extreme-Noise Stress Test — MIMII `-6 dB` Fan (`2,950` test clips)

| Machine ID        |      Test Clips | Autoencoder ROC-AUC | Autoencoder pAUC (0.1) | Baseline ROC-AUC | Baseline pAUC (0.1) |          AUC Gain |
| ----------------- | --------------: | ------------------: | ---------------------: | ---------------: | ------------------: | ----------------: |
| `id_00`         |             814 |              0.5406 |                 0.4980 |           0.5388 |              0.5054 |           +0.0018 |
| `id_02`         |             718 |    **0.7536** |                 0.6020 |           0.6051 |              0.5196 |           +0.1485 |
| `id_04`         |             696 |    **0.6278** |                 0.5036 |           0.4788 |              0.4864 |           +0.1490 |
| `id_06`         |             722 |    **0.8811** |       **0.7365** |           0.5834 |              0.5089 |           +0.2977 |
| **Average** | **2,950** |    **0.7008** |       **0.5850** | **0.5515** |    **0.5051** | **+0.1493** |

### 3. Noise Robustness (`-6 dB` `fan id_06` + Synthetic White Noise)

| Extra White Noise SNR           | Autoencoder ROC-AUC | Baseline ROC-AUC |
| ------------------------------- | ------------------: | ---------------: |
| Clean (`-6 dB` dataset as-is) |    **0.8530** |           0.5834 |
| `+20 dB`                      |    **0.8959** |           0.5647 |
| `+10 dB`                      |    **0.8866** |           0.5687 |
| `0 dB`                        |    **0.7136** |           0.6521 |
| `-5 dB`                       |              0.5028 |           0.7167 |

### 4. Edge Optimization & ONNX INT8 Quantization

Measured on a laptop CPU restricted to **1 execution thread** (`intra_op_num_threads=1`) to simulate a constrained edge device:

| Metric                                                         | Value (`fan_0db_id_00`)                                  |
| -------------------------------------------------------------- | ---------------------------------------------------------- |
| Trainable Parameters                                           | `100,808`                                                |
| PyTorch Checkpoint (`.pt`)                                   | `411.2 KB`                                               |
| ONNX FP32 Model Size                                           | `399.8 KB`                                               |
| **ONNX INT8 Model Size**                                 | **`113.9 KB`** (**71.5% reduction**, < 1 MB) |
| Model Inference Latency — FP32 (10s clip, 1 thread)           | `2.489 ms`                                               |
| **Model Inference Latency — INT8 (10s clip, 1 thread)** | **`2.108 ms`**                                     |
| Mean Score Drift (INT8 vs. FP32)                               | `0.00014`                                                |
| Feature Extraction Time (10s clip)                             | `579.08 ms`                                              |

*Note: All edge latencies were benchmarked on a laptop CPU limited to 1 thread. Physical Raspberry Pi deployment with a USB microphone is planned for Round 2 (offline demonstration).*

---

## Installation & Setup

Python 3.10–3.12 is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/CMD)
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the Full Training, Evaluation & Edge Export Pipeline

```bash
# Train & evaluate all 0 dB fan IDs + export ONNX FP32/INT8 edge metrics
python -m src.run_all --machine fan_0db

# Train & evaluate all -6 dB fan IDs
python -m src.run_all --machine fan

# Run noise-robustness benchmark
python -m src.noise_test --machine fan --id id_06
```

### Quick Smoke Test (Without Downloading MIMII)

```bash
python scripts/make_synthetic_data.py
python -m src.train --machine synthetic_fan --id id_00 --epochs 5
python -m src.evaluate --machine synthetic_fan --id id_00
python -m src.export --machine synthetic_fan --id id_00
```

### Launch the SonicGuard Dashboard

```bash
uvicorn app.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser:

- Select any trained model (`ae_fan_0db_id_06`, `ae_fan_id_06`, etc.) from the top dropdown.
- Pick a real `[NORMAL]` or `[ABNORMAL]` test clip from the dataset selector, or upload any `.wav` file.
- Open **Model Results & Benchmarks** in the sidebar to view live ROC-AUC tables, baseline comparisons, noise-robustness curves, and INT8 edge telemetry.

### Run Unit Tests

```bash
pytest -q tests
```

---

## Project Structure

```text
SonicGuard/
├── app/
│   └── api.py                 # FastAPI backend (/api/models, /api/score, /api/dataset, /api/results, /api/report)
├── data/                      # MIMII .wav files (ignored in git) + feature cache
├── models/                    # Trained PyTorch (.pt) and ONNX FP32/INT8 (.onnx) checkpoints
├── results/                   # Measured metrics_*.json, robustness_*.json, edge_*.json, summary_*.csv
├── scripts/
│   └── make_synthetic_data.py # Synthetic audio generator for offline smoke tests
├── src/
│   ├── config.py              # Central DSP, model, and training hyperparameters
│   ├── data.py                # MIMII folder discovery and train/test split
│   ├── features.py            # Audio loading (channel 0), log-mel spectrogram, frame stacking, MFCC stats
│   ├── model.py               # BatchNorm Dense Autoencoder (DenseAE)
│   ├── train.py               # Unsupervised normal-only training & threshold calibration
│   ├── score.py               # Inference, error heatmap reconstruction, and clip anomaly scoring
│   ├── baseline.py            # MFCC + Isolation Forest baseline comparator
│   ├── evaluate.py            # ROC-AUC and pAUC(0.1) evaluation against baseline
│   ├── export.py              # ONNX FP32 export, INT8 dynamic quantization, and 1-thread latency benchmark
│   ├── noise_test.py          # Multi-SNR additive white noise robustness test
│   └── run_all.py             # Batch runner across all machine IDs
├── tests/
│   ├── test_features.py       # Feature extraction shape tests
│   └── test_score.py          # Anomaly scoring & error map unit tests
├── index.html                 # SonicGuard interactive HTML/CSS/JS telemetry dashboard
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```
