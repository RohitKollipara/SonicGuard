"""Central settings. Change values here, not inside other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Audio / features
SR = 16000          # MIMII is recorded at 16 kHz
N_FFT = 1024
HOP = 512
N_MELS = 64
CONTEXT = 5         # consecutive mel frames stacked into one input vector

# Model / training
HIDDEN = 128
BOTTLENECK = 8
EPOCHS = 40
BATCH_SIZE = 512
LR = 1e-3
VAL_FRACTION = 0.1
SEED = 42
THRESHOLD_PERCENTILE = 95   # clip-score percentile on training clips used as default alert threshold
