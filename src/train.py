"""Train the autoencoder on normal sounds of one machine id.

    python -m src.train --machine fan --id id_00
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from . import config as C
from .data import get_split
from .features import clip_vectors
from .model import build_model, count_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--id", required=True, dest="machine_id")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--max-clips", type=int, default=None, help="limit training clips (quick tests)")
    args = ap.parse_args()

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    train_paths, _, _ = get_split(args.machine, args.machine_id)
    if args.max_clips:
        train_paths = train_paths[: args.max_clips]
    print(f"Training clips: {len(train_paths)}")

    per_clip = [clip_vectors(p) for p in tqdm(train_paths, desc="features")]
    vecs = np.concatenate(per_clip)
    mean, std = vecs.mean(axis=0), vecs.std(axis=0) + 1e-6
    x_all = ((vecs - mean) / std).astype(np.float32)

    perm = np.random.permutation(len(x_all))
    n_val = int(len(x_all) * C.VAL_FRACTION)
    x_val = torch.from_numpy(x_all[perm[:n_val]])
    x_tr = torch.from_numpy(x_all[perm[n_val:]])

    in_dim = x_all.shape[1]
    model = build_model(in_dim, C.HIDDEN, C.BOTTLENECK)
    print(f"Model parameters: {count_params(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    loss_fn = nn.MSELoss()

    for ep in range(args.epochs):
        model.train()
        idx = torch.randperm(len(x_tr))
        total = 0.0
        for i in range(0, len(idx), C.BATCH_SIZE):
            b = x_tr[idx[i:i + C.BATCH_SIZE]]
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(x_val), x_val).item()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep + 1:3d}  train {total / len(x_tr):.4f}  val {val:.4f}")

    # Default alert threshold: percentile of clip scores on the training clips
    model.eval()
    with torch.no_grad():
        clip_scores = [
            float(((model(torch.from_numpy(((v - mean) / std).astype(np.float32)))
                    - torch.from_numpy(((v - mean) / std).astype(np.float32))) ** 2).mean())
            for v in per_clip
        ]
    threshold = float(np.percentile(clip_scores, C.THRESHOLD_PERCENTILE))

    C.MODELS_DIR.mkdir(exist_ok=True)
    out = C.MODELS_DIR / f"ae_{args.machine}_{args.machine_id}.pt"
    torch.save({
        "state_dict": model.state_dict(), "mean": mean, "std": std, "threshold": threshold,
        "cfg": {"in_dim": in_dim, "hidden": C.HIDDEN, "bottleneck": C.BOTTLENECK,
                "context": C.CONTEXT, "n_mels": C.N_MELS},
    }, out)
    print(f"Saved {out}  (threshold {threshold:.4f})")


if __name__ == "__main__":
    main()
