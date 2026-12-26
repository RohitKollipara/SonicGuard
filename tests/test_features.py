import numpy as np
from src.config import SR, N_MELS, CONTEXT
from src.features import log_mel, stack_frames, mfcc_stats


def test_shapes():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(SR * 2).astype(np.float32) * 0.1
    mel = log_mel(y)
    assert mel.shape[0] == N_MELS
    vecs = stack_frames(mel)
    assert vecs.shape == (mel.shape[1] - CONTEXT + 1, N_MELS * CONTEXT)
    assert mfcc_stats(y).shape == (40,)
