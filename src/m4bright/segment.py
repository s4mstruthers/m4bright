"""Split the timeline into chapters and windows, and stitch windows back together.

All positions are integer sample offsets, measured from the start of the book.
Converting times to samples exactly once, here, is what lets the pipeline
guarantee that the enhanced book has precisely as many samples as the
original, so every chapter marker still lands on the same moment.

Windowing
---------
Models work on bounded chunks, so each chapter is cut into windows of about
``window`` samples that overlap their neighbours by ``overlap`` samples::

    |------ w0 ------|
                 |------ w1 ------|
                              |------ w2 ------|
                 <ov>         <ov>

Window sizes are evened out across the chapter, so the last window is never a
tiny sliver with too little context for the model.

Stitching
---------
In each overlap, the end of the previous window fades out while the start of
the next fades in. Both are enhancements of the *same* audio, so they are
almost perfectly correlated. For correlated signals the fade curves must sum
to 1 (**equal-gain**: a raised-cosine, ``cos²`` / ``sin²``); the
**equal-power** curves (``cos`` / ``sin``, whose *squares* sum to 1) suit
uncorrelated material and would add a ~3 dB swell mid-overlap here. Both are
smooth (no corners, hence no clicks); equal-gain is the default.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

#: Signature of the function that enhances one window: (audio, sr) -> (audio, sr).
EnhanceFn = Callable[[np.ndarray, int], tuple[np.ndarray, int]]

CrossfadeCurve = Literal["equal_gain", "equal_power"]


@dataclass(frozen=True)
class Span:
    """A half-open range of samples ``[start, end)``.

    Attributes:
        index: Position of this span in its list.
        start: First sample.
        end: One past the last sample.
    """

    index: int
    start: int
    end: int

    @property
    def length(self) -> int:
        """Number of samples in the span."""
        return self.end - self.start


# --------------------------------------------------------------------------
# Chapters
# --------------------------------------------------------------------------


def chapter_spans(chapter_starts: Sequence[float | Fraction], total_samples: int, sample_rate: int) -> list[Span]:
    """Turn chapter start times into contiguous sample spans covering the book.

    Chapter *end* times are deliberately ignored: real files sometimes have
    small gaps or overlaps between chapters. Each span runs from its chapter's
    start to the next chapter's start, the first starts at sample 0 and the
    last ends at ``total_samples``, so the spans tile the audio exactly.

    Args:
        chapter_starts: Start time of each chapter in seconds, ascending.
            Empty means "one span for the whole file".
        total_samples: Number of samples in the decoded audio.
        sample_rate: Sample rate of the decoded audio.

    Returns:
        Non-overlapping spans whose lengths sum to ``total_samples``. A span
        can be empty if two chapters start at the same sample; it is kept so
        span indices always equal chapter indices.
    """
    if total_samples <= 0:
        return []
    bounds = [0]
    for t in list(chapter_starts)[1:]:
        # round(Fraction) rounds half to even, exactly and deterministically.
        pos = round(Fraction(t) * sample_rate)
        # Clamp into range and keep positions non-decreasing.
        bounds.append(min(max(pos, bounds[-1]), total_samples))
    bounds.append(total_samples)
    return [Span(i, a, b) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]


def quiet_split_points(
    audio: np.ndarray,
    target_length: int,
    search: int,
    frame: int,
) -> list[int]:
    """Choose cut points about ``target_length`` apart, each at a quiet moment.

    Used to break files without chapters (or a single enormous chapter) into
    resumable parts. Each cut is placed at the quietest ``frame``-sized block
    within ``±search`` samples of the ideal position, so it falls in a pause
    between words rather than mid-syllable.

    Args:
        audio: 1-D samples of the span to split (may be a memory map).
        target_length: Desired part length in samples.
        search: How far either side of the ideal point to look.
        frame: Size of the blocks whose energy is compared.

    Returns:
        Ascending cut positions relative to the start of ``audio`` (not
        including 0 or ``len(audio)``). Empty if no split is needed.
    """
    n = len(audio)
    cuts: list[int] = []
    pos = target_length
    # Stop early enough that the final part is not tiny.
    while pos < n - target_length // 2:
        lo = max(pos - search, (cuts[-1] if cuts else 0) + frame)
        hi = min(pos + search, n - frame)
        if hi <= lo:
            break
        n_frames = (hi - lo) // frame
        block = np.asarray(audio[lo:lo + n_frames * frame], dtype=np.float32).reshape(n_frames, frame)
        energy = np.einsum("ij,ij->i", block, block)  # sum of squares per frame
        quietest = int(np.argmin(energy))
        cut = lo + quietest * frame + frame // 2
        cuts.append(cut)
        pos = cut + target_length
    return cuts


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


def window_spans(start: int, end: int, window: int, overlap: int) -> list[Span]:
    """Cut ``[start, end)`` into evenly sized windows that overlap by ``overlap``.

    Args:
        start: First sample of the region (absolute).
        end: One past the last sample (absolute).
        window: Maximum window length in samples.
        overlap: Overlap between consecutive windows in samples.

    Returns:
        Windows covering the region. Consecutive windows overlap by exactly
        ``overlap`` samples; a region no longer than ``window`` is one window.

    Raises:
        ValueError: If ``window`` is not more than twice ``overlap`` (each
            window needs a part that is not crossfaded).
    """
    if window <= 2 * overlap:
        raise ValueError(f"window ({window}) must be more than twice the overlap ({overlap})")
    length = end - start
    if length <= 0:
        return []
    if length <= window:
        return [Span(0, start, end)]
    # Fewest windows of at most `window` samples, then share the length out
    # evenly so every window is about the same size.
    count = math.ceil((length - overlap) / (window - overlap))
    size = math.ceil((length + (count - 1) * overlap) / count)
    hop = size - overlap
    spans = []
    for k in range(count):
        s = start + k * hop
        e = end if k == count - 1 else s + size
        spans.append(Span(k, s, e))
    return spans


def crossfade_curves(length: int, curve: CrossfadeCurve = "equal_gain") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fade_out, fade_in)`` gain curves for a crossfade.

    Curves are sampled at the centre of each sample period, so they are
    symmetric and never exactly 0 or 1 inside the overlap.

    Args:
        length: Overlap length in samples.
        curve: ``"equal_gain"`` (fade_out + fade_in = 1, for correlated
            signals such as two enhancements of the same audio) or
            ``"equal_power"`` (fade_out² + fade_in² = 1, for unrelated audio).

    Returns:
        Two float32 arrays of ``length`` samples.
    """
    t = (np.arange(length, dtype=np.float64) + 0.5) / max(length, 1)
    fade_in = np.sin(0.5 * np.pi * t)
    fade_out = np.cos(0.5 * np.pi * t)
    if curve == "equal_gain":
        fade_in, fade_out = fade_in**2, fade_out**2
    elif curve != "equal_power":
        raise ValueError(f"Unknown crossfade curve {curve!r}")
    return fade_out.astype(np.float32), fade_in.astype(np.float32)


# --------------------------------------------------------------------------
# Rate conversion of positions and length fitting
# --------------------------------------------------------------------------


def scale_position(pos: int, in_rate: int, out_rate: int) -> int:
    """Map a sample position from one sample rate to another.

    Used when an engine returns audio at a different rate from its input.
    Mapping absolute *positions* (not lengths) means adjacent windows and
    chapters always meet at the same output sample, so rounding can never
    open a gap or create an overlap between them.

    Args:
        pos: Position at ``in_rate``.
        in_rate: Source sample rate.
        out_rate: Target sample rate.

    Returns:
        The corresponding position at ``out_rate``.
    """
    if in_rate == out_rate:
        return pos
    return round(Fraction(pos * out_rate, in_rate))


def fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Pad with zeros or trim the end so ``audio`` has exactly ``length`` samples.

    Models often return a few samples more or fewer than they were given
    (STFT framing, internal resampling). The difference is at the end of a
    window, where the next window's crossfade covers it.

    Args:
        audio: 1-D array.
        length: Required number of samples.

    Returns:
        A 1-D array of exactly ``length`` samples.
    """
    n = audio.shape[0]
    if n == length:
        return audio
    if n > length:
        return audio[:length]
    return np.concatenate([audio, np.zeros(length - n, dtype=audio.dtype)])


# --------------------------------------------------------------------------
# Stitching
# --------------------------------------------------------------------------


def enhance_span(
    audio: np.ndarray,
    span: Span,
    enhance: EnhanceFn,
    sample_rate: int,
    *,
    window: int,
    overlap: int,
    curve: CrossfadeCurve = "equal_gain",
    on_window: Callable[[int, int], None] | None = None,
    origin: int = 0,
) -> Iterator[np.ndarray]:
    """Enhance one span window by window, yielding stitched output blocks.

    Output is streamed: at most one window plus one overlap is held in
    memory, however long the span is. The blocks, concatenated, are exactly
    ``scale_position(span.end) - scale_position(span.start)`` samples at the
    engine's output rate, and this is asserted.

    Args:
        audio: The whole book's samples (typically a memory map); only
            ``audio[span.start:span.end]`` is read.
        span: The region to enhance.
        enhance: Engine function ``(samples, sr) -> (samples, out_sr)``.
        sample_rate: Rate of ``audio``.
        window: Window length in samples.
        overlap: Overlap length in samples.
        curve: Crossfade curve (see :func:`crossfade_curves`).
        on_window: Optional progress callback ``(done, total)`` per window.
        origin: Absolute book position of ``audio[0]``. When ``audio`` holds
            only one chapter, this keeps rate conversion anchored to absolute
            positions, so chapters processed separately still join exactly.

    Yields:
        float32 blocks of enhanced audio, in order.

    Raises:
        RuntimeError: If the engine changes its output rate between windows.
        AssertionError: If the stitched length is wrong (a bug).
    """
    windows = window_spans(span.start, span.end, window, overlap)
    out_rate: int | None = None
    carry: np.ndarray | None = None  # end of the previous window, awaiting its crossfade
    emitted = 0

    for k, w in enumerate(windows):
        result, rate = enhance(np.ascontiguousarray(audio[w.start:w.end], dtype=np.float32), sample_rate)
        if out_rate is None:
            out_rate = rate
        elif rate != out_rate:
            raise RuntimeError(f"Engine changed its output rate ({out_rate} -> {rate} Hz)")

        # Where this window sits in the output, from absolute positions.
        o_start = scale_position(origin + w.start, sample_rate, out_rate)
        o_end = scale_position(origin + w.end, sample_rate, out_rate)
        y = fit_length(np.asarray(result, dtype=np.float32).reshape(-1), o_end - o_start).copy()

        if carry is not None:
            # Blend the overlap: previous window fading out, this one fading in.
            m = carry.shape[0]
            fade_out, fade_in = crossfade_curves(m, curve)
            y[:m] = carry * fade_out + y[:m] * fade_in

        if k + 1 < len(windows):
            # Hold back the part of this window that the next one overlaps.
            next_start = scale_position(origin + windows[k + 1].start, sample_rate, out_rate)
            keep = next_start - o_start
            block, carry = y[:keep], y[keep:]
        else:
            block, carry = y, None
        emitted += block.shape[0]
        yield block
        if on_window is not None:
            on_window(k + 1, len(windows))

    if out_rate is not None:
        expected = (scale_position(origin + span.end, sample_rate, out_rate)
                    - scale_position(origin + span.start, sample_rate, out_rate))
        assert emitted == expected, f"stitched {emitted} samples, expected {expected}"
