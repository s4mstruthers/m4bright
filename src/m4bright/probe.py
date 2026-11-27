"""Read an audio file's structure with ``ffprobe`` into plain dataclasses.

:func:`probe` is the first step of every command. It records everything the
rest of the pipeline must preserve or reproduce: the audio stream's format,
the container's metadata tags, the chapter list and whether the file carries
an embedded cover picture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from m4bright.utils import ffmpeg

#: Seconds to wait for ffprobe before assuming macOS is blocking the file.
PROBE_TIMEOUT_S = 90


@dataclass(frozen=True)
class Chapter:
    """One chapter marker.

    Attributes:
        index: Zero-based position in the chapter list.
        start: Start time in seconds.
        end: End time in seconds.
        title: Chapter title ("" if untitled).
    """

    index: int
    start: float
    end: float
    title: str

    @property
    def duration(self) -> float:
        """Length of the chapter in seconds."""
        return self.end - self.start


@dataclass(frozen=True)
class AudioStream:
    """The primary audio stream of a file.

    Attributes:
        index: ffmpeg stream index (used with ``-map 0:<index>``).
        codec: Codec name, e.g. ``"aac"`` or ``"mp3"``.
        sample_rate: Samples per second.
        channels: Channel count (1 = mono, 2 = stereo).
        bit_rate: Bits per second, or None if the container does not say.
        start_time: Where the stream starts on the file's timeline, in
            seconds. Usually 0, but some encoders start audio a little later
            (e.g. 0.05 s) and chapter times are on that same timeline.
    """

    index: int
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None
    start_time: float = 0.0


@dataclass(frozen=True)
class CoverArt:
    """An embedded cover picture (an ``attached_pic`` video stream).

    Attributes:
        index: ffmpeg stream index of the picture.
        codec: ``"mjpeg"`` or ``"png"`` (occasionally others).
        width: Width in pixels.
        height: Height in pixels.
    """

    index: int
    codec: str
    width: int
    height: int

    @property
    def extension(self) -> str:
        """The file extension to use when extracting the picture losslessly."""
        return {"mjpeg": "jpg", "png": "png", "bmp": "bmp", "gif": "gif"}.get(self.codec, "img")


@dataclass(frozen=True)
class BookInfo:
    """Everything m4bright needs to know about an input file.

    Attributes:
        path: The probed file.
        format_name: ffmpeg's container name(s), e.g. ``"mov,mp4,m4a,3gp,3g2,mj2"``.
        duration: Container duration in seconds.
        bit_rate: Overall container bit rate, if known.
        tags: Container-level metadata tags (lower-cased keys).
        audio: The primary audio stream.
        chapters: Chapter markers, sorted by start time (may be empty).
        cover: The embedded cover picture, if any.
        start_time: Container start time in seconds (``duration`` is
            measured from here, so the timeline ends at
            ``start_time + duration``).
    """

    path: Path
    format_name: str
    duration: float
    bit_rate: int | None
    tags: dict[str, str]
    audio: AudioStream
    chapters: list[Chapter] = field(default_factory=list)
    cover: CoverArt | None = None
    start_time: float = 0.0

    @property
    def audio_bit_rate(self) -> int | None:
        """Best estimate of the audio bit rate in bits per second.

        Some files only report an overall container bit rate (which includes
        the cover picture), so the stream's own value is preferred.
        """
        return self.audio.bit_rate or self.bit_rate


def _to_int(value: object) -> int | None:
    """Convert an ffprobe numeric string to int, returning None if absent/invalid."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def probe(path: str | Path) -> BookInfo:
    """Probe a media file with ffprobe.

    Args:
        path: The audio/audiobook file to inspect.

    Returns:
        A :class:`BookInfo` describing the file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file contains no audio stream.
        TimeoutError: If the file cannot be read in time (e.g. iCloud Drive).
        m4bright.utils.ffmpeg.FFmpegError: If ffprobe cannot read the file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    cmd = [
        ffmpeg.find_binary("ffprobe"),
        "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams", "-show_chapters",
        str(path),
    ]
    try:
        # Reading the header takes milliseconds; a long wait means macOS is
        # holding the file (typically iCloud Drive syncing or evicting it).
        data = json.loads(ffmpeg.run(cmd, timeout=PROBE_TIMEOUT_S).stdout)
    except TimeoutError:
        raise TimeoutError(
            f"macOS did not let ffprobe read {path.name} within {PROBE_TIMEOUT_S} s. If the file is in "
            "iCloud Drive, it may be syncing or not downloaded: open it in Finder, wait for the download "
            "to finish, and try again."
        ) from None
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    # The cover is a "video" stream flagged as an attached picture; it must be
    # told apart from real video so it is never mistaken for content.
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValueError(f"{path.name} contains no audio stream.")
    a = audio_streams[0]
    audio = AudioStream(
        index=int(a["index"]),
        codec=a.get("codec_name", "unknown"),
        sample_rate=int(a["sample_rate"]),
        channels=int(a["channels"]),
        bit_rate=_to_int(a.get("bit_rate")),
        start_time=float(a.get("start_time") or 0.0),
    )

    cover = None
    for s in streams:
        if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") == 1:
            cover = CoverArt(
                index=int(s["index"]),
                codec=s.get("codec_name", "unknown"),
                width=int(s.get("width", 0)),
                height=int(s.get("height", 0)),
            )
            break

    chapters = [
        Chapter(
            index=i,
            start=float(c["start_time"]),
            end=float(c["end_time"]),
            title=c.get("tags", {}).get("title", ""),
        )
        for i, c in enumerate(sorted(data.get("chapters", []), key=lambda c: float(c["start_time"])))
    ]

    # Tag keys vary in case between containers ("TITLE" in FLAC, "title" in
    # MP4); normalise so comparisons in the verify step are simple.
    tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}

    return BookInfo(
        path=path,
        format_name=fmt.get("format_name", ""),
        duration=float(fmt.get("duration", 0.0)),
        bit_rate=_to_int(fmt.get("bit_rate")),
        tags=tags,
        audio=audio,
        chapters=chapters,
        cover=cover,
        start_time=float(fmt.get("start_time") or 0.0),
    )
