"""Shared pytest fixtures: synthetic audiobooks built with ffmpeg.

Tests never depend on real audiobooks or AI models. Instead, ffmpeg generates
a small but realistic M4B on the fly: a 220 Hz tone with a little noise (so
AAC has something non-trivial to encode), three chapters whose titles contain
characters that FFMETADATA must escape, typical audiobook tags and a PNG
cover stored as an ``attached_pic`` stream.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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
    channels: int = 1,
    sample_rate: int = SAMPLE_RATE,
    with_cover: bool = True,
    with_chapters: bool = True,
) -> Path:
    """Generate a synthetic audiobook with ffmpeg.

    Args:
        directory: Where to write the file (and its helper files).
        name: Output file name; the extension picks the format.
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
        for start, end, title in CHAPTERS:
            lines += ["", "[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}",
                      f"title={_ffmetadata_escape(title)}"]
    meta.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # aevalsrc evaluates one expression per channel ("|" separates them).
    tone = "0.3*sin(2*PI*220*t)+0.02*(random(0)*2-1)"
    expr = tone if channels == 1 else f"{tone}|0.3*sin(2*PI*165*t)+0.02*(random(1)*2-1)"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y",
           "-f", "lavfi", "-i", f"aevalsrc={expr}:s={sample_rate}:d={DURATION_S}",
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
    return out


@pytest.fixture(scope="session")
def synthetic_book(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A mono 44.1 kHz M4B with 3 chapters, tags and a PNG cover."""
    return make_book(tmp_path_factory.mktemp("book"))


@pytest.fixture(scope="session")
def stereo_book(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A stereo 22.05 kHz M4B (a common audiobook format) with chapters and cover."""
    return make_book(tmp_path_factory.mktemp("stereo"), channels=2, sample_rate=22050)
