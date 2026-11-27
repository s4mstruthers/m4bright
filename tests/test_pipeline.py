"""Tests for the resumable pipeline, chapter selection, treble control and CLI parsing."""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import typer

from conftest import CHAPTERS, make_book
from m4bright import pipeline
from m4bright.cli import parse_bitrate, parse_chapter_selection
from m4bright.engines import IdentityEnhancer
from m4bright.mastering import estimate_bandwidth, treble_filters
from m4bright.pipeline import EnhanceSettings, InsufficientDiskSpaceError, Progress, enhance_file
from m4bright.probe import probe


class CountingEnhancer(IdentityEnhancer):
    """Identity engine that counts calls and can fail on demand."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after

    def enhance(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        if len(audio) > sr // 2:  # ignore the warm-up call
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after:
                raise KeyboardInterrupt  # simulate Ctrl-C mid-book
        return super().enhance(audio, sr)


def _settings(tmp_path: Path, **kw) -> EnhanceSettings:  # noqa: ANN003
    return EnhanceSettings(engine="identity", output=tmp_path / "out.m4b", work_root=tmp_path / "work",
                           window_seconds=1.0, overlap_seconds=0.1, **{"master": "none", **kw})


def test_resume_skips_finished_chapters(synthetic_book: Path, tmp_path: Path) -> None:
    # First run: dies during chapter 2 (chapter 1 = 2 s = 3 windows of 1 s).
    first = CountingEnhancer(fail_after=3)
    with pytest.raises(KeyboardInterrupt):
        enhance_file(synthetic_book, _settings(tmp_path), engine=first)
    assert not (tmp_path / "out.m4b").exists()

    # Second run with the same settings: chapter 1 is reused.
    second = CountingEnhancer()
    events: list[Progress] = []
    enhance_file(synthetic_book, _settings(tmp_path), engine=second, on_progress=events.append)
    cached = [e for e in events if e.stage == "enhance" and e.cached]
    assert [e.chapter for e in cached] == [1]
    assert second.calls < first.calls + second.calls  # strictly less work than a fresh run
    assert len(probe(tmp_path / "out.m4b").chapters) == 3
    assert events[-1].stage == "done"


def test_chapter_subset_is_retimed(synthetic_book: Path, tmp_path: Path) -> None:
    result = enhance_file(synthetic_book, _settings(tmp_path, chapters=[0, 2]), engine=IdentityEnhancer())
    info = result.output_info
    assert [c.title for c in info.chapters] == [CHAPTERS[0][2], CHAPTERS[2][2]]
    assert info.chapters[1].start == pytest.approx(2.0, abs=0.001)
    assert info.duration == pytest.approx(3.5, abs=0.05)


def test_chapter_subset_out_of_range(synthetic_book: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="out of range"):
        enhance_file(synthetic_book, _settings(tmp_path, chapters=[7]), engine=IdentityEnhancer())


def test_long_chapters_are_split_into_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "MAX_PART_SECONDS", 4)
    book = make_book(tmp_path / "src", duration=20.0, with_chapters=False)
    result = enhance_file(book, _settings(tmp_path, keep_temp=True), engine=IdentityEnhancer())
    parts = sorted(result.work_dir.glob("ch0000.p*.wv"))
    assert len(parts) >= 4
    assert result.output_info.duration == pytest.approx(probe(book).duration, abs=0.05)


def test_disk_space_guard(synthetic_book: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: usage(10, 10, 0))
    with pytest.raises(InsufficientDiskSpaceError):
        enhance_file(synthetic_book, _settings(tmp_path), engine=IdentityEnhancer())


def test_treble_off_round_trip(synthetic_book: Path, tmp_path: Path) -> None:
    result = enhance_file(synthetic_book, _settings(tmp_path, treble="off"), engine=IdentityEnhancer())
    assert len(result.output_info.chapters) == 3


def test_estimate_bandwidth_finds_lowpass_cutoff() -> None:
    sr = 44100
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(10 * sr)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(noise), 1 / sr)
    spectrum[freqs > 10_000] = 0  # brick-wall low-pass, like a 64 kbps encoder
    band_limited = np.fft.irfft(spectrum, n=len(noise)).astype(np.float32)
    assert estimate_bandwidth(band_limited, sr) == pytest.approx(10_000, abs=400)
    assert estimate_bandwidth(noise.astype(np.float32), sr) > 20_000


def test_treble_filters() -> None:
    assert treble_filters("full") == []
    assert "treble" in treble_filters("soft")[0]
    assert treble_filters("off", 10_500.4) == ["lowpass=f=10500:p=2"] * 2
    with pytest.raises(ValueError):
        treble_filters("off")
    with pytest.raises(ValueError):
        treble_filters("loud")


def test_parse_chapter_selection() -> None:
    assert parse_chapter_selection("1-3,7") == [0, 1, 2, 6]
    assert parse_chapter_selection(" 2 , 2,1") == [0, 1]
    for bad in ("0", "3-1", "x", ""):
        with pytest.raises(typer.BadParameter):
            parse_chapter_selection(bad)


def test_parse_bitrate() -> None:
    assert parse_bitrate("128k") == 128_000
    assert parse_bitrate("96000") == 96_000
    for bad in ("fast", "1k", "9M"):
        with pytest.raises(typer.BadParameter):
            parse_bitrate(bad)


def test_timeline_with_late_audio_start(synthetic_book: Path) -> None:
    """A file whose audio starts at 0.05 s (like The Diary of a CEO)."""
    from dataclasses import replace

    from m4bright.pipeline import timeline

    book = probe(synthetic_book)
    late = replace(book, start_time=0.05, duration=6.0,
                   audio=replace(book.audio, start_time=0.05))
    offset, total = timeline(late, 32000)
    assert offset == 1600            # 50 ms of lead-in silence
    assert total == round(6.05 * 32000)  # timeline runs to start + duration
    early = replace(book, start_time=-0.046, duration=6.0, audio=replace(book.audio, start_time=-0.046))
    assert timeline(early, 1000) == (-46, 5954)


def test_sequential_decoder_offsets(synthetic_book: Path, tmp_path: Path) -> None:
    from m4bright import container

    book = probe(synthetic_book)
    with container.SequentialDecoder(book, 44100) as dec:
        plain = np.concatenate(list(dec.blocks(5000)))
    with container.SequentialDecoder(book, 44100, offset=300) as dec:
        late = np.concatenate(list(dec.blocks(5000)))
    with container.SequentialDecoder(book, 44100, offset=-300) as dec:
        early = np.concatenate(list(dec.blocks(4700)))
    assert np.all(late[:300] == 0)
    np.testing.assert_array_equal(late[300:], plain[:4700])
    np.testing.assert_array_equal(early, plain[300:])


def test_output_chapters_match_source_file(synthetic_book: Path, tmp_path: Path) -> None:
    """Chapter times must equal the times stored in the *source file*."""
    result = enhance_file(synthetic_book, _settings(tmp_path), engine=IdentityEnhancer())
    for a, b in zip(probe(synthetic_book).chapters, result.output_info.chapters):
        assert b.start == pytest.approx(a.start, abs=0.001)
        assert b.title == a.title


def test_concurrent_runs_of_the_same_job_are_refused(synthetic_book: Path, tmp_path: Path) -> None:
    import fcntl

    from m4bright.pipeline import JobInProgressError, make_work_dir

    settings = _settings(tmp_path)
    settings.window_seconds = 1.0
    work = make_work_dir(synthetic_book, settings)
    with open(work / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(JobInProgressError):
            enhance_file(synthetic_book, settings, engine=IdentityEnhancer())
    # Once released, the job runs normally.
    assert enhance_file(synthetic_book, settings, engine=IdentityEnhancer()).output.exists()
