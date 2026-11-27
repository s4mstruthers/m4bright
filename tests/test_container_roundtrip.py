"""Round-trip tests: with the identity engine, chapters, tags and cover survive.

These run the real pipeline (ffmpeg decode → engine → encode → atom patch →
verify) on synthetic books, so they exercise every container code path
without needing an AI model.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import CHAPTERS, EXTRA_MP4_TAGS, TAGS, make_book
from m4bright import container
from m4bright.engines import IdentityEnhancer, create_engine
from m4bright.pipeline import EnhanceSettings, default_output_path, enhance_file
from m4bright.probe import probe
from m4bright.utils import ffmpeg, mp4meta
from m4bright.verify import Expected, VerificationError, verify


def _enhance(source: Path, out: Path, tmp_path: Path, **kwargs) -> Path:  # noqa: ANN003
    """Run the pipeline with the identity engine into ``out``."""
    kwargs.setdefault("master", "none")
    settings = EnhanceSettings(engine="identity", output=out, work_root=tmp_path / "work", **kwargs)
    return enhance_file(source, settings, engine=IdentityEnhancer()).output


# --------------------------------------------------------------------------
# FFMETADATA parsing and writing
# --------------------------------------------------------------------------


def test_ffmetadata_parses_escapes_multiline_and_mixed_timebases() -> None:
    text = (
        ";FFMETADATA1\n"
        "title=A \\= B \\; C \\# D \\\\ E\n"
        "description=line one\\\nline two\n"
        "; a comment line\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=4559563\ntitle=001\n"
        "[CHAPTER]\nTIMEBASE=1/10000000\nSTART=45595630000\nEND=90723149210\ntitle=002\n"
    )
    meta = container.parse_ffmetadata(text)
    assert meta.tags["title"] == "A = B ; C # D \\ E"
    assert meta.tags["description"] == "line one\nline two"
    assert [c.title for c in meta.chapters] == ["001", "002"]
    assert meta.chapters[1].start == Fraction(4559563, 1000)
    assert meta.chapters[1].end == Fraction(9072314921, 1000000)


def test_ffmetadata_round_trip_normalises_to_milliseconds() -> None:
    meta = container.FFMetadata(
        tags={"title": "Odd = title; #1", "comment": "two\nlines"},
        chapters=[container.MetaChapter(Fraction(0), Fraction(45595630000, 10_000_000), {"title": "Ch; 1"})],
    )
    text = container.format_ffmetadata(meta)
    assert "TIMEBASE=1/10000000" not in text
    assert "TIMEBASE=1/1000\nSTART=0\nEND=4559563" in text
    again = container.parse_ffmetadata(text)
    assert again.tags == meta.tags
    assert again.chapters[0].title == "Ch; 1"


def test_prepare_output_metadata_drops_stale_and_appends_note() -> None:
    meta = container.FFMetadata(tags={
        "title": "T", "comment": "Original", "iTunSMPB": "x", "encoder": "y", "grouping": "",
    })
    out = container.prepare_output_metadata(meta, "Enhanced with m4bright")
    assert out.tags == {"title": "T", "comment": "Original\n\nEnhanced with m4bright"}
    # The input object is left untouched.
    assert meta.tags["iTunSMPB"] == "x"
    assert container.prepare_output_metadata(container.FFMetadata(), "note").tags["comment"] == "note"


# --------------------------------------------------------------------------
# MP4 atom patching
# --------------------------------------------------------------------------


def test_mp4meta_adds_native_and_freeform_atoms(tmp_path: Path) -> None:
    book = make_book(tmp_path, with_cover=False)
    tags = probe(book).tags
    # Written by the fixture via mp4meta.add_tags; read back by ffprobe.
    assert tags["sort_name"] == EXTRA_MP4_TAGS["sort_name"]
    assert tags["publisher"] == EXTRA_MP4_TAGS["PUBLISHER"]
    # The file still decodes completely after patching.
    assert probe(book).duration == pytest.approx(6.0, abs=0.05)


def test_mp4meta_refuses_faststart_layout(tmp_path: Path) -> None:
    book = make_book(tmp_path, with_cover=False)
    fast = tmp_path / "fast.m4b"
    ffmpeg.run(ffmpeg.ffmpeg_cmd("-i", str(book), "-map", "0:a", "-c", "copy",
                                 "-movflags", "+faststart", "-f", "mp4", str(fast)))
    with pytest.raises(mp4meta.MP4PatchError):
        mp4meta.add_tags(fast, {"PUBLISHER": "x"})


# --------------------------------------------------------------------------
# Full identity round trips
# --------------------------------------------------------------------------


def test_identity_round_trip_preserves_everything(synthetic_book: Path, tmp_path: Path) -> None:
    out = _enhance(synthetic_book, tmp_path / "out.m4b", tmp_path)
    src, dst = probe(synthetic_book), probe(out)

    assert [c.title for c in dst.chapters] == [t for _, _, t in CHAPTERS]
    for a, b in zip(src.chapters, dst.chapters):
        assert b.start == pytest.approx(a.start, abs=0.001)
    assert dst.duration == pytest.approx(src.duration, abs=0.05)

    for key, value in {**TAGS, **EXTRA_MP4_TAGS}.items():
        if key == "comment":
            continue
        assert dst.tags[key.lower()] == value, key
    assert dst.tags["comment"].startswith("Original comment\n\nEnhanced with m4bright")
    assert "itunsmpb" not in dst.tags  # stale gapless data was not copied

    assert dst.cover is not None and dst.cover.codec == "png"
    assert dst.audio.channels == src.audio.channels
    assert dst.audio.codec == "aac"
    # Exactly one QuickTime chapter text track (the one Apple Books reads).
    streams = ffmpeg.run([ffmpeg.find_binary("ffprobe"), "-v", "error", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", str(out)]).stdout.decode().split()
    assert streams.count("data") == 1


def test_identity_round_trip_cover_is_bit_exact(synthetic_book: Path, tmp_path: Path) -> None:
    out = _enhance(synthetic_book, tmp_path / "out.m4b", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = container.extract_cover(probe(synthetic_book), tmp_path / "a")
    b = container.extract_cover(probe(out), tmp_path / "b")
    assert a is not None and b is not None
    assert a.read_bytes() == b.read_bytes()


def test_identity_round_trip_audio_is_transparent(synthetic_book: Path, tmp_path: Path) -> None:
    """The decoded output should match the decoded input closely (AAC is lossy)."""
    out = _enhance(synthetic_book, tmp_path / "out.m4b", tmp_path)
    n_in = container.decode_to_raw(probe(synthetic_book), tmp_path / "in.f32", 44100)
    n_out = container.decode_to_raw(probe(out), tmp_path / "out.f32", 44100)
    assert abs(n_in - n_out) < 0.05 * 44100
    a = container.open_raw(tmp_path / "in.f32")[:n_in]
    b = container.open_raw(tmp_path / "out.f32")[:n_in]
    # Correlation near 1 means no time shift (AAC priming handled) and no damage.
    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr > 0.99


def test_stereo_low_rate_book_keeps_layout(stereo_book: Path, tmp_path: Path) -> None:
    out = _enhance(stereo_book, tmp_path / "out.m4b", tmp_path)
    info = probe(out)
    assert info.audio.channels == 2
    assert info.audio.sample_rate == 22050
    assert len(info.chapters) == 3


def test_long_book_keeps_quicktime_chapter_track(tmp_path: Path) -> None:
    """Regression: on long books the MP4 chapter track used to overflow and vanish."""
    book = make_book(tmp_path / "src", duration=900.0)
    out = _enhance(book, tmp_path / "out.m4b", tmp_path)
    streams = ffmpeg.run([ffmpeg.find_binary("ffprobe"), "-v", "error", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", str(out)]).stdout.decode().split()
    assert "data" in streams
    assert len(probe(out).chapters) == 3


@pytest.mark.parametrize("suffix", [".mp3", ".flac", ".wav"])
def test_plain_audio_inputs(tmp_path: Path, suffix: str) -> None:
    if suffix == ".mp3" and not ffmpeg.has_encoder("libmp3lame"):
        pytest.skip("this ffmpeg has no MP3 encoder (e.g. the app's LGPL build)")
    src = make_book(tmp_path / "src", name=f"plain{suffix}", with_cover=False, with_chapters=False)
    out = _enhance(src, default_output_path(src).with_name(f"x.enhanced{suffix}"), tmp_path)
    info = probe(out)
    assert info.duration == pytest.approx(6.0, abs=0.06)
    assert out.name == f"x.enhanced{suffix}"


def test_default_output_path() -> None:
    assert default_output_path(Path("/a/My Book.M4B")) == Path("/a/My Book.enhanced.m4b")


def test_refuses_to_overwrite_input(synthetic_book: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never overwrites"):
        _enhance(synthetic_book, synthetic_book, tmp_path)


def test_input_is_never_modified(synthetic_book: Path, tmp_path: Path) -> None:
    before = (synthetic_book.stat().st_mtime_ns, synthetic_book.read_bytes())
    _enhance(synthetic_book, tmp_path / "out.m4b", tmp_path)
    assert (synthetic_book.stat().st_mtime_ns, synthetic_book.read_bytes()) == before


def test_work_dir_removed_unless_keep_temp(synthetic_book: Path, tmp_path: Path) -> None:
    settings = EnhanceSettings(engine="identity", output=tmp_path / "a.m4b", work_root=tmp_path / "w1", master="none")
    r = enhance_file(synthetic_book, settings, engine=IdentityEnhancer())
    assert not r.work_dir.exists()
    settings = EnhanceSettings(engine="identity", output=tmp_path / "b.m4b", work_root=tmp_path / "w2", keep_temp=True,
                               master="none")
    r = enhance_file(synthetic_book, settings, engine=IdentityEnhancer())
    assert (r.work_dir / "output.ffmeta").exists()


def test_verify_reports_every_problem(synthetic_book: Path) -> None:
    info = probe(synthetic_book)
    meta = container.FFMetadata(
        tags={"title": "Wrong"},
        chapters=[container.MetaChapter(Fraction(0), Fraction(1), {"title": "Nope"})],
    )
    with pytest.raises(VerificationError) as exc:
        verify(info, Expected(meta, duration=99.0, has_cover=True))
    text = str(exc.value)
    assert "chapter count" in text and "title is" in text and "duration" in text and "'title' changed" in text


def test_create_engine() -> None:
    assert create_engine("identity").name == "identity"
    with pytest.raises(ValueError, match="Unknown engine"):
        create_engine("nope")
