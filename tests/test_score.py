import numpy as np

import src.score as scoring
from src.score import Scorer


def test_score_audio_blends_top_frame_and_mel_band_errors(monkeypatch):
    frame_values = np.array([1, 2, 3, 4, 9, 10, 11, 12, 13, 14], dtype=np.float32)
    band_values = np.arange(10, dtype=np.float32)
    context_values = np.array([0, 20], dtype=np.float32)
    context = len(context_values)
    error_cube = (
        frame_values[:, None, None]
        + context_values[None, :, None]
        + band_values[None, None, :]
    )
    frame_errors = error_cube.reshape(len(frame_values), -1)
    mel = np.zeros((len(band_values), len(frame_values) + context - 1), dtype=np.float32)
    scorer = Scorer.__new__(Scorer)
    scorer.cfg = {"context": context, "n_mels": len(band_values)}
    scorer.frame_errors = lambda _: frame_errors
    monkeypatch.setattr(scoring, "log_mel", lambda _: mel)
    monkeypatch.setattr(scoring, "stack_frames", lambda *_: np.zeros_like(frame_errors))

    clip_score, returned_mel, error_map, frame_scores = scorer.score_audio(np.zeros(1))

    expected_frame_scores = error_cube.mean(axis=(1, 2))
    top_frame_score = np.mean(np.sort(expected_frame_scores)[-1:])
    band_means = error_cube.mean(axis=(0, 1))
    top_band_score = np.mean(np.sort(band_means)[-8:])
    np.testing.assert_allclose(clip_score, 0.6 * top_frame_score + 0.4 * top_band_score)
    np.testing.assert_array_equal(returned_mel, mel)
    np.testing.assert_array_equal(frame_scores, expected_frame_scores)
    expected_map = np.zeros_like(mel)
    counts = np.zeros(mel.shape[1], dtype=np.float32)
    for offset in range(context):
        expected_map[:, offset:offset + len(frame_errors)] += error_cube[:, offset, :].T
        counts[offset:offset + len(frame_errors)] += 1
    expected_map /= np.maximum(counts, 1)
    np.testing.assert_array_equal(error_map, expected_map)