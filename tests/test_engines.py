"""Smoke tests for the AI engines on a short real-speech-like clip.

These need the optional engine packages and downloaded weights, so they are
skipped automatically when either is missing (e.g. in a fresh checkout or CI).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from m4bright import models


def _clip(sr: int, seconds: float = 5.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(int(sr * seconds)) / sr
    f0 = 140 + 10 * np.sin(2 * np.pi * 3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 15)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t) ** 2)
    return (0.25 * x / np.abs(x).max() + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None or not models.RESEMBLE_MLX.path.exists(),
                    reason="MLX or Resemble weights not installed")
@pytest.mark.parametrize("denoise_only", [False, True])
def test_resemble_smoke(denoise_only: bool) -> None:
    from m4bright.engines.resemble import ResembleEnhancer

    engine = ResembleEnhancer(denoise_only=denoise_only)
    engine.load("auto")
    x = _clip(44100)
    y, sr = engine.enhance(x, 44100)
    assert sr == 44100 and y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all() and 0.05 < np.abs(y).max() <= 1.0
    # Seeded per window: the same input gives the same output.
    np.testing.assert_array_equal(y, engine.enhance(x, 44100)[0])
    with pytest.raises(ValueError):
        engine.enhance(x, 48000)


@pytest.mark.skipif(importlib.util.find_spec("clearvoice") is None
                    or not (models.MODELS_DIR / "clearvoice").exists(),
                    reason="clearvoice or its weights not installed")
def test_clearvoice_smoke() -> None:
    from m4bright.engines.clearvoice import ClearVoiceEnhancer

    engine = ClearVoiceEnhancer()
    engine.load("auto")
    x = _clip(48000, 3.0)
    y, sr = engine.enhance(x, 48000)
    assert sr == 48000 and y.shape == x.shape and np.isfinite(y).all()
    # Silence must not crash the super-resolution stage.
    z, _ = engine.enhance(np.zeros(4800, dtype=np.float32), 48000)
    assert z.shape == (4800,)


def test_recommended_window_scales_with_ram() -> None:
    from m4bright.engines.resemble import recommended_window_seconds

    assert recommended_window_seconds(16 * 2**30) == 10.0
    assert recommended_window_seconds(8 * 2**30) == 8.0
    assert recommended_window_seconds(128 * 2**30) == 30.0
