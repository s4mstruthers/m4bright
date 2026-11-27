"""Split a book's timeline into chapters (and, from milestone 3, windows).

All positions are integer sample offsets. Converting chapter times to samples
exactly once, here, is what lets the pipeline guarantee that the enhanced book
has precisely as many samples as the original, so every chapter marker still
lands on the same moment.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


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
        Non-empty, non-overlapping spans whose lengths sum to ``total_samples``.
    """
    if total_samples <= 0:
        return []
    bounds = [0]
    for t in list(chapter_starts)[1:]:
        # round(Fraction) rounds half to even, exactly and deterministically.
        pos = round(Fraction(t) * sample_rate)
        # Clamp into range and keep positions strictly increasing; chapters
        # that start at the same sample (or beyond the end) are merged.
        pos = min(max(pos, bounds[-1]), total_samples)
        bounds.append(pos)
    bounds.append(total_samples)
    spans: list[Span] = []
    for start, end in zip(bounds, bounds[1:]):
        spans.append(Span(len(spans), start, end))
    return spans


def scale_position(pos: int, in_rate: int, out_rate: int) -> int:
    """Map a sample position from one sample rate to another.

    Used when an engine returns audio at a different rate from its input.
    Mapping *positions* (not lengths) means adjacent spans always meet at the
    same output sample, so no rounding gap or overlap can appear between them.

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


def fit_length(audio, length: int):  # noqa: ANN001, ANN201 - numpy in, numpy out
    """Pad with zeros or trim the end so ``audio`` has exactly ``length`` samples.

    Models often return a few samples more or fewer than they were given
    (STFT framing, resampling). The difference is a handful of samples at the
    end of a window, which the crossfade or the next window then covers.

    Args:
        audio: 1-D NumPy array.
        length: Required number of samples.

    Returns:
        A 1-D array of exactly ``length`` samples.
    """
    import numpy as np

    n = audio.shape[0]
    if n == length:
        return audio
    if n > length:
        return audio[:length]
    return np.concatenate([audio, np.zeros(length - n, dtype=audio.dtype)])
