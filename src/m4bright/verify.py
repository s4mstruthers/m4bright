"""Check that an enhanced file kept everything that matters from its source.

This is the last pipeline step, and the reason m4bright exists: whatever the
AI engine did to the sound, the book must still be the same *book*, with the
same chapters at the same times, the same tags and the same cover.
"""

from __future__ import annotations

from dataclasses import dataclass

from m4bright.container import FFMetadata
from m4bright.probe import BookInfo

#: Chapter start times must match to within this many seconds (1 ms).
CHAPTER_TOLERANCE_S = 0.001
#: Durations must match to within this many seconds (50 ms). AAC works in
#: 1024-sample frames, so a tiny difference at the very end is expected.
DURATION_TOLERANCE_S = 0.050


class VerificationError(RuntimeError):
    """Raised when the output does not faithfully reproduce the source.

    Attributes:
        problems: Human-readable descriptions of each mismatch.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Output verification failed:\n  - " + "\n  - ".join(problems))


@dataclass(frozen=True)
class Expected:
    """What the output file should contain.

    Attributes:
        metadata: The tags and chapters that were written.
        duration: Expected audio duration in seconds.
        has_cover: Whether a cover picture was attached.
    """

    metadata: FFMetadata
    duration: float
    has_cover: bool


def find_problems(output: BookInfo, expected: Expected, *, check_tags: bool = True) -> list[str]:
    """Compare a probed output file with what was meant to be written.

    Args:
        output: Probe result of the newly written file.
        expected: The intended contents.
        check_tags: Compare tags (disabled for formats such as WAV that can
            only store a handful of tags).

    Returns:
        A list of problems; empty if the file is correct.
    """
    problems: list[str] = []

    # --- Chapters: count, titles and start times -------------------------
    want = expected.metadata.chapters
    got = output.chapters
    if len(got) != len(want):
        problems.append(f"chapter count is {len(got)}, expected {len(want)}")
    for i, (w, g) in enumerate(zip(want, got), start=1):
        if g.title != w.title:
            problems.append(f"chapter {i} title is {g.title!r}, expected {w.title!r}")
        if abs(g.start - float(w.start)) > CHAPTER_TOLERANCE_S:
            problems.append(
                f"chapter {i} starts at {g.start:.3f}s, expected {float(w.start):.3f}s"
            )

    # --- Duration --------------------------------------------------------
    if abs(output.duration - expected.duration) > DURATION_TOLERANCE_S:
        problems.append(
            f"duration is {output.duration:.3f}s, expected {expected.duration:.3f}s"
        )

    # --- Cover -----------------------------------------------------------
    if expected.has_cover and output.cover is None:
        problems.append("the cover picture is missing")

    # --- Tags ------------------------------------------------------------
    if check_tags:
        for key, value in expected.metadata.tags.items():
            actual = output.tags.get(key.lower())
            if actual is None:
                problems.append(f"tag {key!r} is missing")
            elif actual != value:
                problems.append(f"tag {key!r} changed: {actual[:60]!r} (expected {value[:60]!r})")
    return problems


def verify(output: BookInfo, expected: Expected, *, check_tags: bool = True) -> None:
    """Raise if the output file does not match what was intended.

    Args:
        output: Probe result of the newly written file.
        expected: The intended contents.
        check_tags: See :func:`find_problems`.

    Raises:
        VerificationError: Listing every mismatch found.
    """
    problems = find_problems(output, expected, check_tags=check_tags)
    if problems:
        raise VerificationError(problems)
