"""Loudness measurement (and, from milestone 6, loudness mastering).

Terminology used throughout:

* **LUFS** - integrated loudness per EBU R128 / ITU-R BS.1770: a perceptually
  weighted average that ignores silence (it is "gated").
* **True peak (dBTP)** - the peak of the waveform *between* samples, found by
  oversampling. It is what a lossy decoder can actually produce, so it is the
  safe value to limit against before AAC encoding.
* **RMS (dBFS)** - the plain root-mean-square level, the measure ACX uses for
  its -23 to -18 dB loudness window.
* **Sample peak (dBFS)** - the largest absolute sample value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from m4bright.utils import ffmpeg


@dataclass(frozen=True)
class LoudnessReport:
    """Loudness statistics of a whole file.

    Attributes:
        integrated_lufs: EBU R128 integrated loudness.
        loudness_range_lu: EBU R128 loudness range (how much the level varies).
        true_peak_dbtp: Highest inter-sample peak.
        rms_dbfs: Overall RMS level (unweighted, ungated).
        peak_dbfs: Highest sample peak.
    """

    integrated_lufs: float
    loudness_range_lu: float
    true_peak_dbtp: float
    rms_dbfs: float
    peak_dbfs: float


def _search_float(pattern: str, text: str, what: str) -> float:
    """Find the last match of ``pattern`` in ffmpeg's log and return it as float.

    The *last* match is used because ffmpeg may print intermediate values
    before the final summary.

    Raises:
        ValueError: If the value is missing from the log.
    """
    matches = re.findall(pattern, text)
    if not matches:
        raise ValueError(f"Could not find {what} in ffmpeg output.")
    value = matches[-1]
    # Digital silence is reported as "-inf"; float() understands that.
    return float(value)


def parse_loudness_log(log: str) -> LoudnessReport:
    """Parse the summary printed by ffmpeg's ``ebur128`` and ``astats`` filters.

    Args:
        log: ffmpeg's stderr from a run using :func:`loudness_filter`.

    Returns:
        The parsed :class:`LoudnessReport`.

    Raises:
        ValueError: If any expected value is missing.
    """
    num = r"(-?inf|-?\d+(?:\.\d+)?)"
    return LoudnessReport(
        integrated_lufs=_search_float(rf"I:\s+{num} LUFS", log, "integrated loudness"),
        loudness_range_lu=_search_float(rf"LRA:\s+{num} LU\b", log, "loudness range"),
        true_peak_dbtp=_search_float(rf"Peak:\s+{num} dBFS", log, "true peak"),
        rms_dbfs=_search_float(rf"RMS level dB:\s+{num}", log, "RMS level"),
        peak_dbfs=_search_float(rf"Peak level dB:\s+{num}", log, "peak level"),
    )


def loudness_filter() -> str:
    """Return the ffmpeg filter chain that measures loudness in a single pass.

    * ``ebur128=peak=true`` computes integrated loudness, loudness range and
      the true peak (4x oversampled). ``framelog=quiet`` suppresses its
      10-per-second progress lines so only the final summary is logged.
    * ``astats`` adds plain RMS and sample peak for the whole file. Only the
      overall values are requested, which keeps it cheap.
    """
    return (
        "ebur128=peak=true:framelog=quiet,"
        "astats=measure_perchannel=none:measure_overall=RMS_level+Peak_level"
    )


def measure_loudness(path: str | Path, *, start: float | None = None, duration: float | None = None) -> LoudnessReport:
    """Measure the loudness of a file (or an excerpt of it).

    The audio is decoded and analysed entirely inside ffmpeg; nothing is
    written to disk. ffmpeg decodes AAC at several hundred times real time on
    Apple Silicon, so even a long book takes well under a minute.

    Args:
        path: The audio file.
        start: Optional excerpt start, in seconds.
        duration: Optional excerpt length, in seconds.

    Returns:
        The measured :class:`LoudnessReport`.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    args: list[str] = ["-nostats"]
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    # -vn/-sn/-dn: ignore the cover picture and any data streams entirely.
    args += ["-i", str(path), "-vn", "-sn", "-dn", "-af", loudness_filter(), "-f", "null", "-"]
    proc = ffmpeg.run(ffmpeg.ffmpeg_cmd(*args))
    return parse_loudness_log(proc.stderr.decode("utf-8", "replace"))
