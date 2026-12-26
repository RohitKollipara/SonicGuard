"""Robustness: add extra white noise to the test clips and see how AUC drops.

    python -m src.noise_test --machine fan --id id_00
Note: the dataset already contains factory noise; "clean" below means the dataset as-is.
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from . import config as C
from .data import get_split
from .features import load_audio, mfcc_stats
from .score import Scorer

SNRS = [None, 20, 10, 0, -5]     # None = dataset as-is, others = extra noise at that SNR in dB


def add_noise(y, snr_db, rng):
    power = float(np.mean(y ** 2)) + 1e-12
    n = rng.normal(0, 1, len(y)).astype(np.float32)
    n *= np.sqrt(power / (10 ** (snr_db / 10))) / (n.std() + 1e-12)
    return y + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--id", required=True, dest="machine_id")
    args = ap.parse_args()

    train_paths, test_paths, labels = get_split(args.machine, args.machine_id)
    scorer = Scorer(C.MODELS_DIR / f"ae_{args.machine}_{args.machine_id}.pt")

    x_tr = np.stack([mfcc_stats(load_audio(p)) for p in tqdm(train_paths, desc="baseline fit")])
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6
    clf = IsolationForest(n_estimators=200, random_state=C.SEED).fit((x_tr - mu) / sd)

    rng = np.random.default_rng(C.SEED)
    ae = {s: [] for s in SNRS}
    bl = {s: [] for s in SNRS}
    for p in tqdm(test_paths, desc="noisy test"):
        y = load_audio(p)
        for s in SNRS:
            yn = y if s is None else add_noise(y, s, rng)
            ae[s].append(scorer.score_audio(yn)[0])
            bl[s].append(float(-clf.score_samples(((mfcc_stats(yn) - mu) / sd)[None])[0]))

    result = {}
    for s in SNRS:
        name = "clean" if s is None else f"{s}dB"
        result[name] = {
            "autoencoder_roc_auc": float(roc_auc_score(labels, ae[s])),
            "baseline_roc_auc": float(roc_auc_score(labels, bl[s])),
        }
    C.RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"{args.machine}_{args.machine_id}"
    (C.RESULTS_DIR / f"robustness_{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    names = list(result.keys())
    plt.figure(figsize=(6, 3.5))
    plt.plot(names, [result[n]["autoencoder_roc_auc"] for n in names], "o-", label="Autoencoder")
    plt.plot(names, [result[n]["baseline_roc_auc"] for n in names], "s--", label="MFCC + IsolationForest")
    plt.xlabel("Extra noise (SNR)"); plt.ylabel("ROC-AUC"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / f"robustness_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()