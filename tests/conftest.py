"""Shared pytest fixtures: synthetic audiobooks built with ffmpeg.

Tests never depend on real audiobooks or AI models. Instead, ffmpeg generates
a small but realistic M4B on the fly: a 220 Hz tone with a little noise (so
AAC has something non-trivial to encode), three chapters whose titles contain
characters that FFMETADATA must escape, typical audiobook tags and a PNG
cover stored as an ``attached_pic`` stream.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from m4bright.utils.mp4meta import add_tags

# Keep every test (including worker subprocesses, which inherit the
# environment) out of the user's real ~/Library/Caches/m4bright. This must be
# set before m4bright.pipeline is imported, hence module level.
os.environ["M4BRIGHT_WORK_ROOT"] = tempfile.mkdtemp(prefix="m4bright-test-work-")

#: The chapter layout of the synthetic book: (start_ms, end_ms, title).
#: Titles deliberately include ";", "=", "#", non-ASCII and emoji, which the
#: FFMETADATA format has to escape correctly to survive a round trip.
CHAPTERS = [
    (0, 2000, "Opening"),
    (2000, 4500, "The Middle; with = signs # and commas"),
    (4500, 6000, "Épilogue ✨"),
]

#: Container tags written into the synthetic book.
TAGS = {
    "title": "Synthetic Book",
    "artist": "Test Narrator",
    "album": "Synthetic Book",
    "genre": "Audiobook",
    "date": "2026",
    "comment": "Original comment",
}

#: Tags ffmpeg can read but not write (sort-order and freeform iTunes
#: atoms), added to M4B fixtures with m4bright's own atom writer, as found in
#: real Audible-derived books.
EXTRA_MP4_TAGS = {
    "sort_name": "Synthetic Book, The",
    "sort_artist": "Narrator, Test",
    "PUBLISHER": "Test Audio",
    "LANGUAGE": "eng",
}

#: A stale gapless-playback tag that must NOT be copied to the output.
STALE_MP4_TAGS = {"iTunSMPB": " 00000000 00000840 000001C0 0000000000041E00"}

DURATION_S = 6.0
SAMPLE_RATE = 44100


def _ffmetadata_escape(text: str) -> str:
    """Escape a value for an FFMETADATA file (``=``, ``;``, ``#``, ``\\`` and newline)."""
    for ch in ("\\", "=", ";", "#", "\n"):
        text = text.replace(ch, "\\" + ch)
    return text


def _run(cmd: list[str]) -> None:
    """Run an ffmpeg command quietly, failing the test session loudly on error."""
    subprocess.run(cmd, check=True, capture_output=True)


def make_book(
    directory: Path,
    *,
    name: str = "book.m4b",
    duration: float = DURATION_S,
    channels: int = 1,
    sample_rate: int = SAMPLE_RATE,
    with_cover: bool = True,
    with_chapters: bool = True,
) -> Path:
    """Generate a synthetic audiobook with ffmpeg.

    Args:
        directory: Where to write the file (and its helper files).
        name: Output file name; the extension picks the format.
        duration: Length in seconds (chapters stay as in :data:`CHAPTERS`,
            the last one running to the end).
        channels: 1 for mono, 2 for stereo (the right channel is a lower tone).
        sample_rate: Sample rate of the encoded audio.
        with_cover: Embed a PNG cover as an attached picture.
        with_chapters: Write the three :data:`CHAPTERS`.

    Returns:
        Path to the generated file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    meta = directory / f"{name}.ffmeta"
    lines = [";FFMETADATA1"] + [f"{k}={_ffmetadata_escape(v)}" for k, v in TAGS.items()]
    if with_chapters:
        for i, (start, end, title) in enumerate(CHAPTERS):
            if i == len(CHAPTERS) - 1:
                end = round(duration * 1000)
            lines += ["", "[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}",
                      f"title={_ffmetadata_escape(title)}"]
    meta.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # aevalsrc evaluates one expression per channel ("|" separates them).
    tone = "0.3*sin(2*PI*220*t)+0.02*(random(0)*2-1)"
    expr = tone if channels == 1 else f"{tone}|0.3*sin(2*PI*165*t)+0.02*(random(1)*2-1)"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y",
           "-f", "lavfi", "-i", f"aevalsrc={expr}:s={sample_rate}:d={duration}",
           "-i", str(meta)]

    out = directory / name
    if with_cover:
        cover = directory / "cover.png"
        if not cover.exists():
            _run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
                  "-i", "color=c=0x3366cc:s=64x64", "-frames:v", "1", str(cover)])
        cmd += ["-i", str(cover), "-map", "0:a", "-map", "2:v",
                "-c:v", "copy", "-disposition:v:0", "attached_pic"]
    else:
        cmd += ["-map", "0:a"]
    cmd += ["-map_metadata", "1"]
    if with_chapters:
        cmd += ["-map_chapters", "1"]

    suffix = out.suffix.lower()
    if suffix in {".m4b", ".m4a"}:
        cmd += ["-c:a", "aac", "-b:a", "64k", "-f", "mp4"]
    elif suffix == ".mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", "64k", "-id3v2_version", "3"]
    elif suffix == ".flac":
        cmd += ["-c:a", "flac"]
    elif suffix == ".wav":
        cmd += ["-c:a", "pcm_s16le"]
    _run(cmd + [str(out)])
    if suffix in {".m4b", ".m4a"}:
        add_tags(out, {**EXTRA_MP4_TAGS, **STALE_MP4_TAGS})
    return out


@pytest.fixture(scope="session")
def synthetic_book(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A mono 44.1 kHz M4B with 3 chapters, tags and a PNG cover."""
    return make_book(tmp_path_factory.mktemp("book"))


@pytest.fixture(scope="session")
def stereo_book(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A stereo 22.05 kHz M4B (a common audiobook format) with chapters and cover."""
    return make_book(tmp_path_factory.mktemp("stereo"), channels=2, sample_rate=22050)
