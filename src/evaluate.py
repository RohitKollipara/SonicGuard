"""Compare the autoencoder with the baseline and save results/metrics.json.

    python -m src.evaluate --machine fan --id id_00
    python -m src.evaluate --machine fan --id id_00 --test-id id_02     # cross-machine test
"""
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from . import config as C
from .baseline import baseline_scores
from .data import get_split
from .score import Scorer


def metrics(labels, scores):
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pauc_0.1": float(roc_auc_score(labels, scores, max_fpr=0.1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--id", required=True, dest="machine_id")
    ap.add_argument("--test-id", default=None, help="evaluate on a different machine id")
    args = ap.parse_args()

    test_id = args.test_id or args.machine_id
    train_paths, _, _ = get_split(args.machine, args.machine_id)
    _, test_paths, labels = get_split(args.machine, test_id)

    scorer = Scorer(C.MODELS_DIR / f"ae_{args.machine}_{args.machine_id}.pt")
    ae = [scorer.score_file(p) for p in tqdm(test_paths, desc="autoencoder")]
    bl = baseline_scores(train_paths, test_paths)

    result = {
        "machine": args.machine, "train_id": args.machine_id, "test_id": test_id,
        "n_test_clips": len(test_paths), "n_abnormal": int(sum(labels)),
        "autoencoder": metrics(labels, ae),
        "baseline_mfcc_isolation_forest": metrics(labels, bl),
    }
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / f"metrics_{args.machine}_{args.machine_id}_on_{test_id}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
