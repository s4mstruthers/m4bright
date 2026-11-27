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

import numpy as np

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


# --------------------------------------------------------------------------
# Treble (high-frequency) control
# --------------------------------------------------------------------------

#: Treble settings accepted by :func:`treble_filters`.
TREBLE_CHOICES = ("full", "soft", "off")


def estimate_bandwidth(audio: np.ndarray, sample_rate: int, *, floor_db: float = 45.0) -> float:
    """Estimate the highest frequency that carries real content in a recording.

    Low-bit-rate AAC/MP3 encoders discard everything above a cut-off (often
    10-16 kHz). Generative enhancement fills that empty band with invented
    "air", which can sound trebly. Knowing the original cut-off lets
    ``--treble off`` remove exactly the invented part.

    Method: average the power spectrum over the excerpt (Hann-windowed
    frames, 50% overlap), smooth it over 200 Hz, and return the highest
    frequency still within ``floor_db`` of the strongest region.

    Args:
        audio: Mono samples of the *original* recording (tens of seconds).
        sample_rate: Their sample rate.
        floor_db: How far below the peak counts as "no content".

    Returns:
        The estimated bandwidth in Hz (at most the Nyquist frequency).
    """
    n = 4096
    x = np.asarray(audio, dtype=np.float32)
    if x.shape[0] < n:
        return sample_rate / 2
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2]
    psd = (np.abs(np.fft.rfft(frames * np.hanning(n).astype(np.float32), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n, 1 / sample_rate)
    smooth = max(1, int(200 / (sample_rate / n)))
    psd = np.convolve(psd, np.ones(smooth) / smooth, mode="same")
    level = 10 * np.log10(psd + 1e-20)
    above = np.nonzero(level >= level.max() - floor_db)[0]
    return float(freqs[above[-1]]) if above.size else sample_rate / 2


def treble_filters(choice: str, bandwidth: float | None = None) -> list[str]:
    """ffmpeg filters implementing a ``--treble`` choice.

    * ``full``: the model's output unchanged.
    * ``soft``: a gentle high-shelf, -10 dB from ~9.5 kHz, which tames
      invented sibilance and "air" while keeping some extra clarity.
    * ``off``: a 24 dB/octave low-pass at the original recording's
      bandwidth, which removes the invented band entirely.

    Args:
        choice: One of :data:`TREBLE_CHOICES`.
        bandwidth: Original bandwidth in Hz (required for ``"off"``).

    Returns:
        A list of ffmpeg audio filter strings (possibly empty).

    Raises:
        ValueError: For an unknown choice or a missing bandwidth.
    """
    if choice == "full":
        return []
    if choice == "soft":
        return ["treble=g=-10:f=9500:t=o:w=1"]
    if choice == "off":
        if bandwidth is None:
            raise ValueError("treble 'off' needs the original bandwidth")
        # Two cascaded 2nd-order Butterworth low-passes: 24 dB/octave.
        f = round(bandwidth)
        return [f"lowpass=f={f}:p=2", f"lowpass=f={f}:p=2"]
    raise ValueError(f"Unknown treble setting {choice!r}; choose from {', '.join(TREBLE_CHOICES)}")
