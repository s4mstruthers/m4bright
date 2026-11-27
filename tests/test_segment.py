"""Tests for :mod:`m4bright.segment`: windowing, stitching and the exact-length guarantee."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from m4bright.segment import (
    Span,
    chapter_spans,
    crossfade_curves,
    enhance_span,
    fit_length,
    quiet_split_points,
    scale_position,
    window_spans,
)

RNG = np.random.default_rng(1234)


def _identity(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    return audio.copy(), sr


def _stitch(audio: np.ndarray, fn, sr: int = 1000, window: int = 300, overlap: int = 40, **kw) -> np.ndarray:  # noqa: ANN001, ANN003
    span = Span(0, 0, len(audio))
    return np.concatenate(list(enhance_span(audio, span, fn, sr, window=window, overlap=overlap, **kw)) or [np.zeros(0)])


# --------------------------------------------------------------------------
# Chapters
# --------------------------------------------------------------------------


def test_chapter_spans_tile_the_book() -> None:
    spans = chapter_spans([0.0, 2.0, 4.5], total_samples=264_600, sample_rate=44100)
    assert [(s.start, s.end) for s in spans] == [(0, 88200), (88200, 198450), (198450, 264600)]


def test_chapter_spans_ignore_gaps_and_clamp() -> None:
    # First chapter not at 0, a duplicate start, and a start beyond the end.
    spans = chapter_spans([0.5, 1.0, 1.0, 99.0], total_samples=3000, sample_rate=1000)
    assert spans[0].start == 0
    assert spans[-1].end == 3000
    assert sum(s.length for s in spans) == 3000
    assert all(s.length >= 0 for s in spans)
    assert len(spans) == 4  # indices still line up with chapters


def test_chapter_spans_exact_fractions() -> None:
    spans = chapter_spans([Fraction(0), Fraction(4559563, 1000)], total_samples=10**9, sample_rate=32000)
    assert spans[1].start == 145_906_016  # 4559.563 s * 32000, exactly


def test_chapter_spans_without_chapters() -> None:
    assert [(s.start, s.end) for s in chapter_spans([], 500, 100)] == [(0, 500)]


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 299, 300, 301, 560, 561, 1000, 12_345])
def test_window_spans_cover_with_exact_overlap(length: int) -> None:
    windows = window_spans(100, 100 + length, window=300, overlap=40)
    assert windows[0].start == 100 and windows[-1].end == 100 + length
    for a, b in zip(windows, windows[1:]):
        assert a.end - b.start == 40  # exact overlap
    assert all(w.length <= 300 for w in windows)
    # Even sizes: no sliver at the end.
    if len(windows) > 1:
        assert min(w.length for w in windows) >= max(w.length for w in windows) - len(windows)


def test_window_spans_rejects_tiny_windows() -> None:
    with pytest.raises(ValueError):
        window_spans(0, 1000, window=80, overlap=40)


# --------------------------------------------------------------------------
# Crossfade curves
# --------------------------------------------------------------------------


def test_equal_gain_curves_sum_to_one() -> None:
    fade_out, fade_in = crossfade_curves(1000, "equal_gain")
    np.testing.assert_allclose(fade_out + fade_in, 1.0, atol=1e-6)
    assert np.all(np.diff(fade_in) > 0)  # monotonic, so no wobble


def test_equal_power_curves_keep_power() -> None:
    fade_out, fade_in = crossfade_curves(1000, "equal_power")
    np.testing.assert_allclose(fade_out**2 + fade_in**2, 1.0, atol=1e-6)


# --------------------------------------------------------------------------
# Stitching and the exact-length guarantee
# --------------------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 50, 300, 301, 999, 10_007])
def test_identity_stitch_is_transparent(length: int) -> None:
    audio = RNG.standard_normal(length).astype(np.float32)
    out = _stitch(audio, _identity)
    assert out.shape == audio.shape
    np.testing.assert_allclose(out, audio, atol=1e-6)


def test_equal_power_on_correlated_audio_swells() -> None:
    """Why equal-gain is the default: equal-power boosts correlated overlaps by up to √2."""
    audio = np.ones(1000, dtype=np.float32)
    out = _stitch(audio, _identity, curve="equal_power")
    assert out.shape == audio.shape
    assert out.max() == pytest.approx(np.sqrt(2), abs=0.01)


@pytest.mark.parametrize("delta", [-7, -1, 1, 13])
def test_engine_returning_wrong_length_is_fitted(delta: int) -> None:
    def sloppy(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        return fit_length(audio, len(audio) + delta), sr

    audio = RNG.standard_normal(5000).astype(np.float32)
    assert _stitch(audio, sloppy).shape == (5000,)


@pytest.mark.parametrize(("in_sr", "out_sr"), [(1000, 2000), (32000, 44100), (44100, 48000), (48000, 44100)])
def test_rate_changing_engine_gives_exact_scaled_length(in_sr: int, out_sr: int) -> None:
    def resample(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        n = round(len(audio) * out_sr / sr)
        x = np.linspace(0, len(audio) - 1, n)
        return np.interp(x, np.arange(len(audio)), audio).astype(np.float32), out_sr

    length = 3 * in_sr + 17
    audio = RNG.standard_normal(length).astype(np.float32)
    window, overlap = in_sr, in_sr // 20
    # Stitch the book as two chapters to check they meet without gap/overlap.
    spans = [Span(0, 0, length // 2), Span(1, length // 2, length)]
    total = sum(
        sum(b.shape[0] for b in enhance_span(audio, s, resample, in_sr, window=window, overlap=overlap))
        for s in spans
    )
    assert total == scale_position(length, in_sr, out_sr)


def test_stitched_output_has_no_clicks() -> None:
    """A smooth sine stays smooth across every window boundary."""
    sr = 8000
    t = np.arange(10 * sr) / sr
    audio = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def wobble(x: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        # A slightly different gain per window, like a real model would give.
        return x * float(RNG.uniform(0.9, 1.1)), rate

    out = _stitch(audio, wobble, sr=sr, window=sr, overlap=sr // 10)
    # The largest sample-to-sample step of the input sine is ~0.087; a click
    # would be a much bigger jump.
    max_step_in = np.abs(np.diff(audio)).max()
    assert np.abs(np.diff(out)).max() < 1.25 * max_step_in


def test_progress_callback_counts_windows() -> None:
    calls: list[tuple[int, int]] = []
    audio = np.zeros(1000, dtype=np.float32)
    span = Span(0, 0, 1000)
    list(enhance_span(audio, span, _identity, 1000, window=300, overlap=40, on_window=lambda d, n: calls.append((d, n))))
    assert calls[-1][0] == calls[-1][1] == len(calls)


# --------------------------------------------------------------------------
# Quiet split points
# --------------------------------------------------------------------------


def test_quiet_split_points_find_pauses() -> None:
    sr = 1000
    audio = RNG.standard_normal(60 * sr).astype(np.float32)
    for pause in (18_500, 41_200):  # two silent gaps
        audio[pause - 100:pause + 100] = 0.0
    cuts = quiet_split_points(audio, target_length=20 * sr, search=3 * sr, frame=50)
    assert len(cuts) == 2
    assert abs(cuts[0] - 18_500) <= 100
    assert abs(cuts[1] - 41_200) <= 100


def test_quiet_split_points_short_audio() -> None:
    assert quiet_split_points(np.zeros(100, dtype=np.float32), 1000, 100, 10) == []
