import numpy as np

from ink_scout.features import tile_features


def test_synthetic_text_beats_noise_on_stroke_features():
    rng = np.random.default_rng(0)
    noise = (rng.random((128, 128)) * 0.1).astype(np.float32)

    text = np.zeros((128, 128), dtype=np.float32)
    for y in range(20, 120, 20):
        text[y:y + 4, 20:108] = 1.0

    noise_features = tile_features(noise)
    text_features = tile_features(text)

    assert text_features["ridge"] > noise_features["ridge"]
    assert text_features["coherence"] > noise_features["coherence"]
    assert text_features["periodicity"] > noise_features["periodicity"]
    assert text_features["comp_med"] > noise_features["comp_med"]
