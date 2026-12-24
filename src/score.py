"""Inference: audio -> anomaly score + error map. Used by evaluate.py and the Streamlit app."""
import numpy as np
import torch

from .features import load_audio, log_mel, stack_frames
from .model import build_model


def summarize_errors(err: np.ndarray, context: int, n_mels: int):
    """Return the clip score, time-aligned error map, and per-frame errors."""
    n = err.shape[0]
    err3 = err.reshape(n, context, n_mels)
    frame_scores = err.mean(axis=1)
    emap = np.zeros((n_mels, n + context - 1), dtype=err.dtype)
    cnt = np.zeros(n + context - 1, dtype=np.float32)
    for c in range(context):
        emap[:, c:c + n] += err3[:, c, :].T
        cnt[c:c + n] += 1
    emap /= np.maximum(cnt, 1)

    k = max(1, int(len(frame_scores) * 0.05))
    top_frame_score = float(np.mean(np.sort(frame_scores)[-k:]))
    band_means = err3.mean(axis=(0, 1))
    band_count = min(8, len(band_means))
    top_band_score = float(np.mean(np.sort(band_means)[-band_count:]))
    clip_score = 0.6 * top_frame_score + 0.4 * top_band_score
    return clip_score, emap, frame_scores


class Scorer:
    def __init__(self, ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]
        self.mean = ck["mean"].astype(np.float32)
        self.std = ck["std"].astype(np.float32)
        self.threshold = float(ck["threshold"])
        self.model = build_model(self.cfg["in_dim"], self.cfg["hidden"], self.cfg["bottleneck"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def frame_errors(self, vecs: np.ndarray) -> np.ndarray:
        """Per-vector, per-feature squared error, shape (n, in_dim)."""
        x = torch.from_numpy((vecs - self.mean) / self.std)
        return ((self.model(x) - x) ** 2).numpy()

    def score_audio(self, y: np.ndarray):
        """Returns (clip_score, mel, error_map, frame_scores). error_map has the same shape as mel."""
        mel = log_mel(y)
        ctx, n_mels = self.cfg["context"], self.cfg["n_mels"]
        err = self.frame_errors(stack_frames(mel, ctx))          # (n, ctx*n_mels)
        clip_score, emap, frame_scores = summarize_errors(err, ctx, n_mels)
        return clip_score, mel, emap, frame_scores

    def score_file(self, path) -> float:
        return self.score_audio(load_audio(path))[0]
