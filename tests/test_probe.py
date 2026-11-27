"""Tests for :mod:`m4bright.probe` and the ``info`` command."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import CHAPTERS, DURATION_S, TAGS, make_book
from m4bright.cli import app, format_duration, parse_timestamp
from m4bright.mastering import measure_loudness
from m4bright.probe import probe


def test_probe_reads_audio_stream(synthetic_book: Path) -> None:
    info = probe(synthetic_book)
    assert info.audio.codec == "aac"
    assert info.audio.sample_rate == 44100
    assert info.audio.channels == 1
    assert info.duration == pytest.approx(DURATION_S, abs=0.05)
    assert info.audio_bit_rate is not None


def test_probe_reads_chapters(synthetic_book: Path) -> None:
    info = probe(synthetic_book)
    assert [c.title for c in info.chapters] == [t for _, _, t in CHAPTERS]
    for chapter, (start_ms, end_ms, _) in zip(info.chapters, CHAPTERS):
        assert chapter.start == pytest.approx(start_ms / 1000, abs=1e-3)
        assert chapter.end == pytest.approx(end_ms / 1000, abs=1e-3)


def test_probe_reads_tags_and_cover(synthetic_book: Path) -> None:
    info = probe(synthetic_book)
    for key, value in TAGS.items():
        assert info.tags[key] == value
    assert info.cover is not None
    assert info.cover.codec == "png"
    assert info.cover.extension == "png"
    assert (info.cover.width, info.cover.height) == (64, 64)


def test_probe_plain_audio_without_chapters_or_cover(tmp_path: Path) -> None:
    wav = make_book(tmp_path, name="plain.wav", with_cover=False, with_chapters=False)
    info = probe(wav)
    assert info.chapters == []
    assert info.cover is None


def test_probe_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "nope.m4b")


def test_measure_loudness(synthetic_book: Path) -> None:
    report = measure_loudness(synthetic_book)
    # A 0.3-amplitude sine has an RMS of 0.3/sqrt(2), about -13.5 dBFS.
    assert report.rms_dbfs == pytest.approx(-13.5, abs=0.5)
    assert report.peak_dbfs < 0
    assert report.true_peak_dbtp >= report.peak_dbfs - 0.1


def test_info_command(synthetic_book: Path) -> None:
    result = CliRunner().invoke(app, ["info", str(synthetic_book)], terminal_width=200)
    assert result.exit_code == 0, result.output
    assert "Synthetic Book" in result.output
    assert "Épilogue" in result.output
    assert "LUFS" in result.output


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30", 30.0), ("12:30", 750.0), ("1:02:03.5", 3723.5)],
)
def test_parse_timestamp(text: str, seconds: float) -> None:
    assert parse_timestamp(text) == seconds


def test_format_duration() -> None:
    assert format_duration(3723.5) == "1:02:03.500"
    assert format_duration(5.25) == "0:05.250"
