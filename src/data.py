"""Dataset layout helper for MIMII-style folders.

Expected layout (what you get after unzipping a MIMII archive):
    data/<machine>/<id_xx>/normal/*.wav
    data/<machine>/<id_xx>/abnormal/*.wav

Split per machine id:
    test     = all abnormal clips + the same number of normal clips (taken from the end of the sorted list)
    train    = remaining normal clips (the model never sees abnormal sounds)
"""
from pathlib import Path
from .config import DATA_DIR


def list_ids(machine: str):
    machine_dir = DATA_DIR / machine
    if not machine_dir.exists():
        return []
    return sorted(p.name for p in machine_dir.iterdir() if p.is_dir() and p.name.startswith("id_"))


def get_split(machine: str, machine_id: str):
    base = DATA_DIR / machine / machine_id
    normal = sorted((base / "normal").glob("*.wav"))
    abnormal = sorted((base / "abnormal").glob("*.wav"))
    if not normal or not abnormal:
        raise FileNotFoundError(
            f"No wav files under {base}/normal and {base}/abnormal. Check the dataset layout in README."
        )
    n_test = min(len(abnormal), len(normal) // 2)
    if n_test <= 0:
        raise ValueError(f"Not enough normal/abnormal clips under {base} for train/test split.")
    train = normal[:-n_test]
    test_normal = normal[-n_test:]
    test_abnormal = abnormal[:n_test]
    test_paths = test_normal + test_abnormal
    test_labels = [0] * len(test_normal) + [1] * len(test_abnormal)
    return train, test_paths, test_labels
