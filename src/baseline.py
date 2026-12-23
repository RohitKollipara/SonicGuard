"""Baseline: MFCC statistics + Isolation Forest (trained on normal clips only)."""
import numpy as np
from sklearn.ensemble import IsolationForest
from tqdm import tqdm
from .features import load_audio, mfcc_stats
from . import config as C

def baseline_scores(train_paths, test_paths, seed: int = C.SEED):
    x_train = np.stack([mfcc_stats(load_audio(p), sr=C.SR) for p in tqdm(train_paths, desc="baseline train")])
    x_test = np.stack([mfcc_stats(load_audio(p), sr=C.SR) for p in tqdm(test_paths, desc="baseline test")])
    mu, sd = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    clf = IsolationForest(n_estimators=200, random_state=seed).fit((x_train - mu) / sd)
    return -clf.score_samples((x_test - mu) / sd)  # higher = more anomalous
