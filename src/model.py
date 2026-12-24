"""Dense Autoencoder for acoustic anomaly detection (MIMII)."""
import torch.nn as nn


class DenseAE(nn.Module):
    """Deeper symmetric autoencoder with BatchNorm + ReLU for noisy industrial audio."""

    def __init__(self, in_dim: int, hidden: int = 128, bottleneck: int = 8):
        super().__init__()
        h2 = max(hidden // 2, bottleneck * 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Linear(h2, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Linear(h2, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x):
        return self.net(x)


def build_model(in_dim: int, hidden: int = 128, bottleneck: int = 8) -> DenseAE:
    return DenseAE(in_dim, hidden, bottleneck)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
