"""Tests for loudness measurement, two-pass mastering and compliance checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import make_book
from m4bright import mastering
from m4bright.engines import IdentityEnhancer
from m4bright.pipeline import EnhanceSettings, enhance_file


def _speechlike(seconds: float, sr: int = 44100, level: float = 0.05) -> np.ndarray:
    """Bursts of harmonic tone with pauses of faint noise, like narration."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sr)) / sr
    voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 8))
    gate = (np.sin(2 * np.pi * 0.5 * t) > -0.2).astype(float)  # talk ~60% of the time
    return (level * voice * gate + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def test_parse_loudnorm_json() -> None:
    log = 'noise\n[Parsed_loudnorm_0 @ 0x1]\n{\n "input_i" : "-27.61", "input_tp" : "-4.47", "input_lra" : "18.06",' \
          ' "input_thresh" : "-39.20", "target_offset" : "0.58"\n}\n'
    m = mastering.parse_loudnorm_json(log)
    assert (m.input_i, m.input_tp, m.target_offset) == (-27.61, -4.47, 0.58)
    with pytest.raises(ValueError):
        mastering.parse_loudnorm_json("no json here")


@pytest.mark.parametrize("preset", ["acx", "podcast"])
def test_two_pass_hits_target(tmp_path: Path, preset: str) -> None:
    from m4bright import container

    sr = 44100
    audio = _speechlike(20.0, sr)
    target = mastering.PRESETS[preset]
    measured = mastering.measure_stream_for_loudnorm([audio], sr, target)
    out = tmp_path / "out.wav"
    container.write_audio([audio], sr, out, filters=mastering.master_filters(target, measured))
    loud = mastering.measure_loudness(out)
    assert loud.integrated_lufs == pytest.approx(target.integrated_lufs, abs=1.0)
    assert loud.true_peak_dbtp <= target.true_peak_dbtp


def test_noise_floor(tmp_path: Path) -> None:
    from m4bright import container

    out = tmp_path / "n.wav"
    audio = _speechlike(10.0)
    container.write_audio([audio], 44100, out)
    # Pauses hold 1e-4 RMS noise = -80 dBFS.
    assert mastering.noise_floor_dbfs(out) == pytest.approx(-80, abs=3)


def test_enhance_with_acx_master_reports_compliance(tmp_path: Path) -> None:
    book = make_book(tmp_path / "src", duration=12.0)
    settings = EnhanceSettings(engine="identity", output=tmp_path / "out.m4b", work_root=tmp_path / "w",
                               master="acx")
    result = enhance_file(book, settings, engine=IdentityEnhancer())
    assert result.compliance is not None
    rms = next(c for c in result.compliance.checks if c.name == "RMS level")
    # A steady tone at -20 LUFS has an RMS close to -20 dB, inside ACX's window.
    assert -23 <= rms.value <= -18
    peak = next(c for c in result.compliance.checks if c.name == "Peak level")
    assert peak.passed


def test_unknown_preset() -> None:
    with pytest.raises(ValueError):
        mastering.check_compliance("x.wav", "loud")


def test_silent_audio_is_not_mastered(tmp_path: Path) -> None:
    """Silence measures -inf LUFS; mastering must skip it rather than fail."""
    target = mastering.PRESETS["acx"]
    measured = mastering.measure_stream_for_loudnorm([np.zeros(44100 * 3, dtype=np.float32)], 44100, target)
    assert not mastering.is_masterable(measured)
    # Even if called, the filter must contain only finite, in-range values.
    chain = ",".join(mastering.master_filters(target, measured))
    assert "inf" not in chain and "nan" not in chain


def test_enhance_silent_book_with_master(tmp_path: Path) -> None:
    from m4bright.engines import IdentityEnhancer

    class Silencer(IdentityEnhancer):
        def enhance(self, audio, sr):  # noqa: ANN001, ANN201
            return np.zeros_like(audio), sr

    book = make_book(tmp_path / "src", duration=8.0)
    settings = EnhanceSettings(engine="identity", output=tmp_path / "out.m4b", work_root=tmp_path / "w", master="acx")
    result = enhance_file(book, settings, engine=Silencer())
    assert result.output.exists()


def test_ffmpeg_errors_are_reported_not_broken_pipe(tmp_path: Path) -> None:
    from m4bright import container
    from m4bright.utils.ffmpeg import FFmpegError

    with pytest.raises(FFmpegError, match="loudnorm|offset|Invalid|Error"):
        container.write_audio([np.zeros(44100 * 20, dtype=np.float32)] * 10, 44100, tmp_path / "x.wav",
                              filters=["loudnorm=offset=inf"])


def test_mastering_is_sample_exact_and_in_place(tmp_path: Path) -> None:
    """Gain + limiter must not add, drop or move a single sample."""
    import subprocess

    from m4bright import container

    sr = 44100
    audio = _speechlike(17.123, sr)
    audio[int(5 * sr)] = 0.95  # a peak the limiter must catch
    target = mastering.PRESETS["acx"]
    measured = mastering.measure_stream_for_loudnorm([audio], sr, target)
    out = tmp_path / "m.wav"
    container.write_audio([audio], sr, out, filters=mastering.master_filters(target, measured))
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "f32le", "-"],
                                     capture_output=True).stdout, "<f4")
    assert len(y) == len(audio)
    # No shift: the output is a scaled copy away from the limited peak.
    a, b = audio[sr:4 * sr], y[sr:4 * sr]
    lag = int(np.argmax(np.correlate(b, a[sr // 2: -sr // 2], "valid"))) - sr // 2
    assert lag == 0
    assert np.abs(y).max() <= 10 ** ((target.true_peak_dbtp - mastering.TRUE_PEAK_MARGIN_DB) / 20) + 1e-3


def test_encoded_true_peak_meets_target(tmp_path: Path) -> None:
    """The feedback loop must bring the *encoded* AAC under the peak target."""
    from m4bright.engines import IdentityEnhancer

    class Hot(IdentityEnhancer):
        """Turns the fixture's tone into loud, peaky audio (worst case for AAC overshoot)."""

        def enhance(self, audio, sr):  # noqa: ANN001, ANN201
            t = np.arange(len(audio)) / sr
            square = np.sign(np.sin(2 * np.pi * 180 * t)) * 0.9  # many sharp edges
            return (square * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))).astype(np.float32), sr

    book = make_book(tmp_path / "src", duration=20.0)
    settings = EnhanceSettings(engine="identity", output=tmp_path / "out.m4b", work_root=tmp_path / "w", master="acx")
    result = enhance_file(book, settings, engine=Hot())
    peak = next(c for c in result.compliance.checks if c.name == "Peak level")
    assert peak.passed, f"encoded true peak {peak.value} dBTP"
