"""Train + evaluate every machine id of one machine type and build a summary table.

    python -m src.run_all --machine fan
    python -m src.run_all --machine fan --ids id_00 id_02 --epochs 30
"""
import argparse
import csv
import json
import subprocess
import sys

from . import config as C
from .data import list_ids


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()

    ids = args.ids or list_ids(args.machine)
    if not ids:
        raise SystemExit(f"No machine IDs found under data/{args.machine}. Check dataset layout.")

    rows = []
    for i in ids:
        print(f"\n===== {args.machine} {i} =====")
        run("src.train", "--machine", args.machine, "--id", i, "--epochs", str(args.epochs))
        run("src.evaluate", "--machine", args.machine, "--id", i)
        r = json.loads((C.RESULTS_DIR / f"metrics_{args.machine}_{i}_on_{i}.json").read_text())
        rows.append({
            "machine_id": i,
            "test_clips": r["n_test_clips"],
            "ae_roc_auc": round(r["autoencoder"]["roc_auc"], 4),
            "ae_pauc": round(r["autoencoder"]["pauc_0.1"], 4),
            "baseline_roc_auc": round(r["baseline_mfcc_isolation_forest"]["roc_auc"], 4),
            "baseline_pauc": round(r["baseline_mfcc_isolation_forest"]["pauc_0.1"], 4),
        })

    if rows:
        avg = {"machine_id": "average", "test_clips": sum(r["test_clips"] for r in rows)}
        for k in ("ae_roc_auc", "ae_pauc", "baseline_roc_auc", "baseline_pauc"):
            avg[k] = round(sum(r[k] for r in rows) / len(rows), 4)
        rows.append(avg)
        C.RESULTS_DIR.mkdir(exist_ok=True)
        out = C.RESULTS_DIR / f"summary_{args.machine}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\n| id | clips | AE AUC | AE pAUC | Baseline AUC | Baseline pAUC |\n|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['machine_id']} | {r['test_clips']} | {r['ae_roc_auc']} | {r['ae_pauc']} | "
                  f"{r['baseline_roc_auc']} | {r['baseline_pauc']} |")
        print(f"\nSaved {out}")

        print(f"\n===== edge export ({args.machine} {ids[0]}) =====")
        run("src.export", "--machine", args.machine, "--id", ids[0])


if __name__ == "__main__":
    main()