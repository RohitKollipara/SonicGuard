"""Small dense autoencoder (small enough for edge devices)."""
import torch
import torch.nn as nn


class DenseAE(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, bottleneck: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x):
        return self.net(x)


def build_model(in_dim: int, hidden: int, bottleneck: int) -> DenseAE:
    return DenseAE(in_dim, hidden, bottleneck)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
