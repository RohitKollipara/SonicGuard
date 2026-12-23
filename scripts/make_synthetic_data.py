"""Create fake MIMII-style data to test the pipeline before the real dataset finishes downloading.

    python scripts/make_synthetic_data.py
Creates data/synthetic_fan/id_00/{normal,abnormal}/*.wav
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, SR

rng = np.random.default_rng(0)
base = DATA_DIR / "synthetic_fan" / "id_00"
(base / "normal").mkdir(parents=True, exist_ok=True)
(base / "abnormal").mkdir(parents=True, exist_ok=True)
t = np.arange(SR * 4) / SR


def fan(abnormal: bool):
    f0 = 120 + rng.normal(0, 1.0)
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3)) * 0.3
    y += rng.normal(0, 0.05, len(t))
    if abnormal:
        y += 0.15 * np.sin(2 * np.pi * 1700 * t) * (np.sin(2 * np.pi * 7 * t) > 0)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


for i in range(150):
    sf.write(base / "normal" / f"{i:08d}.wav", fan(False), SR)
for i in range(40):
    sf.write(base / "abnormal" / f"{i:08d}.wav", fan(True), SR)
print("Wrote synthetic data to", base.parent)
