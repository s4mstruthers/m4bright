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


# --------------------------------------------------------------------------
# Loudness mastering: measure with loudnorm (EBU R128), apply gain + limiter
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MasterPreset:
    """A loudness target.

    Attributes:
        name: Preset name.
        integrated_lufs: Target integrated loudness.
        true_peak_dbtp: Maximum true peak.
        loudness_range_lu: LRA passed to loudnorm's measurement pass (it
            does not change the measurement of integrated loudness or peak).
    """

    name: str
    integrated_lufs: float
    true_peak_dbtp: float
    loudness_range_lu: float = 15.0


#: ACX/Audible: RMS -23..-18 dB and peaks <= -3 dB. -20 LUFS sits in the
#: middle of the RMS window for speech; compliance is verified afterwards.
#: Podcast: the common -16 LUFS / -1.5 dBTP streaming target.
PRESETS: dict[str, MasterPreset] = {
    "acx": MasterPreset("acx", -20.0, -3.0),
    "podcast": MasterPreset("podcast", -16.0, -1.5),
}
MASTER_CHOICES = ("acx", "podcast", "none")


@dataclass(frozen=True)
class LoudnormMeasurement:
    """Values from loudnorm's first (measurement) pass, needed by pass two."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float


def loudnorm_measure_filter(preset: MasterPreset) -> str:
    """Filter for pass one: analyse only, and print the results as JSON."""
    return (f"loudnorm=I={preset.integrated_lufs}:TP={preset.true_peak_dbtp}:"
            f"LRA={preset.loudness_range_lu}:print_format=json")


def parse_loudnorm_json(log: str) -> LoudnormMeasurement:
    """Extract loudnorm's JSON summary from an ffmpeg log.

    Raises:
        ValueError: If no summary is found.
    """
    import json

    start = log.rfind("{")
    end = log.rfind("}")
    if start < 0 or end < start:
        raise ValueError("loudnorm did not print its measurements")
    data = json.loads(log[start:end + 1])
    return LoudnormMeasurement(
        input_i=float(data["input_i"]), input_tp=float(data["input_tp"]),
        input_lra=float(data["input_lra"]), input_thresh=float(data["input_thresh"]),
        target_offset=float(data["target_offset"]),
    )


#: Below this integrated loudness there is nothing meaningful to master
#: (EBU R128's absolute gate is -70 LUFS: silence or near-silence).
MIN_MASTERABLE_LUFS = -70.0


def is_masterable(m: LoudnormMeasurement) -> bool:
    """True if the measured audio is loud enough for loudness normalisation."""
    return bool(np.isfinite(m.input_i)) and m.input_i > MIN_MASTERABLE_LUFS


#: Safety margin between the limiter's sample-peak ceiling and the preset's
#: true-peak target: peaks between samples can exceed the sample peak by a
#: few tenths of a dB on speech.
TRUE_PEAK_MARGIN_DB = 0.5

#: The largest correction mastering will apply, either way.
MAX_GAIN_DB = 30.0

#: Encodes tried while bringing the encoded true peak under the target.
MAX_PEAK_ATTEMPTS = 3


def master_filters(preset: MasterPreset, m: LoudnormMeasurement, ceiling_db: float | None = None) -> list[str]:
    """Filters for pass two: a static gain to the target, then a peak limiter.

    Pass one measures with ``loudnorm`` (EBU R128). Applying the result with
    ``loudnorm`` itself proved unreliable on long books: on a 6 h 45 min book
    the encoded file came out 57 ms long, because loudnorm's output timing
    (it works internally at 192 kHz) drifts from its sample count. A static
    gain plus a delay-compensated lookahead limiter is sample-exact (verified
    on that book at 1 h, 6.4 h and the end) and is also what audiobooks want:
    one gain for the whole book, so the narrator's dynamics are untouched,
    with only the rare peaks above the ceiling held down.

    Args:
        preset: The loudness target.
        m: Pass-one measurements.
        ceiling_db: Limiter ceiling in dBFS; defaults to the preset's
            true-peak target minus :data:`TRUE_PEAK_MARGIN_DB`. The pipeline
            lowers it if the *encoded* file still overshoots (lossy AAC
            creates new peaks when decoded).

    Returns:
        The filter chain as a list.
    """
    gain = preset.integrated_lufs - m.input_i if np.isfinite(m.input_i) else 0.0
    gain = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, gain))
    if ceiling_db is None:
        ceiling_db = preset.true_peak_dbtp - TRUE_PEAK_MARGIN_DB
    ceiling = max(10 ** (ceiling_db / 20), 0.0625)  # alimiter's minimum limit
    return [
        f"volume={gain:.2f}dB",
        # level=0: no automatic make-up gain; latency=1: compensate the
        # lookahead delay so the audio stays exactly in place.
        f"alimiter=limit={ceiling:.4f}:attack=5:release=50:level=0:latency=1",
    ]


def measure_stream_for_loudnorm(blocks, sample_rate: int, preset: MasterPreset,  # noqa: ANN001
                                pre_filters: list[str] | None = None) -> LoudnormMeasurement:
    """Run loudnorm's measurement pass over streamed mono float32 audio.

    Args:
        blocks: Iterable of float32 arrays (e.g. the chapter caches).
        sample_rate: Their sample rate.
        preset: The loudness target.
        pre_filters: Filters applied before measuring (e.g. treble), so the
            measurement matches what pass two will process.

    Returns:
        The measurement.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    import subprocess
    import tempfile

    chain = ",".join([*(pre_filters or []), loudnorm_measure_filter(preset)])
    cmd = ffmpeg.ffmpeg_cmd("-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
                            "-af", chain, "-f", "null", "-")
    with tempfile.TemporaryFile() as log_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_file)
        try:
            assert proc.stdin is not None
            try:
                for block in blocks:
                    proc.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg exited early; its log (below) says why
            proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        log_file.seek(0)
        log = log_file.read().decode("utf-8", "replace")
    if proc.returncode != 0:
        raise ffmpeg.FFmpegError(cmd, proc.returncode, log)
    return parse_loudnorm_json(log)


# --------------------------------------------------------------------------
# Compliance checks (ACX / podcast)
# --------------------------------------------------------------------------


def noise_floor_dbfs(path: str | Path, *, frame_seconds: float = 0.1, percentile: float = 5.0) -> float:
    """Estimate a recording's noise floor in dBFS RMS.

    ACX asks for a noise floor (the level of "room tone" between words) no
    higher than -60 dB RMS. We decode the file, compute the RMS of every
    100 ms frame and take a low percentile: the quietest moments are the
    pauses. Pure digital silence (below -110 dBFS, e.g. padding) is ignored
    so it cannot hide real noise.

    Args:
        path: Audio file.
        frame_seconds: Frame length for the RMS.
        percentile: Which percentile of frame levels counts as the floor.

    Returns:
        Noise floor in dBFS (``-inf`` for a fully silent file).
    """
    import subprocess

    from m4bright.probe import probe

    # Measure at the file's own rate: resampling down would discard noise
    # above the new Nyquist frequency and under-report the floor.
    sr = probe(path).audio.sample_rate
    frame = int(sr * frame_seconds)
    cmd = ffmpeg.ffmpeg_cmd("-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    assert proc.stdout is not None
    levels: list[np.ndarray] = []
    leftover = np.zeros(0, dtype=np.float32)
    while chunk := proc.stdout.read(frame * 4 * 600):  # ~1 minute per read
        x = np.concatenate([leftover, np.frombuffer(chunk, dtype="<f4")])
        n = len(x) // frame
        frames = x[: n * frame].reshape(n, frame)
        levels.append(10 * np.log10(np.einsum("ij,ij->i", frames, frames) / frame + 1e-30))
        leftover = x[n * frame:]
    proc.wait()
    if proc.returncode != 0:
        raise ffmpeg.FFmpegError(cmd, proc.returncode, "decode failed")
    db = np.concatenate(levels) if levels else np.zeros(0)
    db = db[db > -110]
    return float(np.percentile(db, percentile)) if db.size else float("-inf")


@dataclass(frozen=True)
class Check:
    """One compliance rule and whether it passed."""

    name: str
    value: float
    unit: str
    requirement: str
    passed: bool


@dataclass(frozen=True)
class ComplianceReport:
    """All checks for a preset."""

    preset: str
    checks: list[Check]
    loudness: LoudnessReport
    noise_floor: float

    @property
    def passed(self) -> bool:
        """True if every check passed."""
        return all(c.passed for c in self.checks)


def check_compliance(path: str | Path, preset: str = "acx") -> ComplianceReport:
    """Check a finished file against a preset's delivery requirements.

    * ``acx``: RMS between -23 and -18 dB, peaks at most -3 dB (measured as
      true peak, the stricter reading) and noise floor at most -60 dB RMS.
    * ``podcast``: integrated loudness -16 LUFS ±1 LU and true peak at most
      -1.5 dBTP.

    Args:
        path: The audio file.
        preset: ``"acx"`` or ``"podcast"``.

    Returns:
        A :class:`ComplianceReport`.

    Raises:
        ValueError: For an unknown preset.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    loud = measure_loudness(path)
    floor = noise_floor_dbfs(path)
    if preset == "acx":
        checks = [
            Check("RMS level", loud.rms_dbfs, "dB", "-23 to -18 dB", -23.0 <= loud.rms_dbfs <= -18.0),
            Check("Peak level", loud.true_peak_dbtp, "dBTP", "at most -3 dB", loud.true_peak_dbtp <= -3.0),
            Check("Noise floor", floor, "dB", "at most -60 dB", floor <= -60.0),
        ]
    else:
        target = PRESETS[preset]
        checks = [
            Check("Integrated loudness", loud.integrated_lufs, "LUFS", f"{target.integrated_lufs:g} ±1 LU",
                  abs(loud.integrated_lufs - target.integrated_lufs) <= 1.0),
            Check("True peak", loud.true_peak_dbtp, "dBTP", f"at most {target.true_peak_dbtp:g} dBTP",
                  loud.true_peak_dbtp <= target.true_peak_dbtp + 0.05),
        ]
    return ComplianceReport(preset, checks, loud, floor)
