"""Container work: get audio, metadata and cover out of a file, and put them back.

The round trip for an M4B is::

    book.m4b --decode--> audio.f32        (mono float32, model sample rate)
             --export--> metadata.txt     (FFMETADATA: tags + chapters)
             --copy----> cover.jpg|png    (bit-exact cover picture)

    enhanced audio + metadata.txt + cover --encode/mux--> book.enhanced.m4b

Design notes
------------
* **Raw float32 instead of WAV.** Decoded audio is stored as headerless
  little-endian float32 (``.f32``). A 20-hour book at 44.1 kHz is ~12.7 GB,
  well past WAV's 4 GiB limit, and a raw file can be memory-mapped directly
  with :func:`numpy.memmap`, so slicing out a chapter costs no copy and the
  whole book never has to fit in RAM.
* **The cover is re-attached from a separate file.** Stream-copying the
  picture straight from the source file carries over a time base that makes
  ffmpeg's MP4 muxer overflow when it builds the QuickTime chapter track on
  long books. The track is then dropped silently, and Apple Books shows no
  chapters. Extracting the cover first avoids this.
* **Chapters are rewritten with a millisecond time base** for the same
  reason: some files store chapters at 100 ns resolution, which also
  overflows the chapter track.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from m4bright.probe import BookInfo
from m4bright.utils import ffmpeg

log = logging.getLogger(__name__)

#: Tags that describe the *old* encoding or container rather than the book.
#: Copying them would be wrong: ``itunsmpb`` holds gapless-playback priming
#: and length data for the original AAC stream (a player would trim the new
#: stream incorrectly), ``itunnorm`` is Sound Check gain for the old loudness,
#: and the brand/encoder tags are set by the muxer for the new file.
STALE_TAGS = frozenset(
    {"major_brand", "minor_version", "compatible_brands", "encoder", "itunsmpb", "itunnorm"}
)

#: Characters with special meaning in FFMETADATA, which must be escaped.
_FFMETA_SPECIAL = ("\\", "=", ";", "#", "\n")


# --------------------------------------------------------------------------
# FFMETADATA
# --------------------------------------------------------------------------


@dataclass
class MetaChapter:
    """A chapter as stored in an FFMETADATA file.

    Times are exact fractions of a second so that converting between time
    bases never accumulates rounding error.

    Attributes:
        start: Start time in seconds.
        end: End time in seconds.
        tags: Chapter tags; normally just ``{"title": ...}``.
    """

    start: Fraction
    end: Fraction
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def title(self) -> str:
        """The chapter title, or "" if it has none."""
        return self.tags.get("title", "")


@dataclass
class FFMetadata:
    """The global tags and chapters of a file, as in an FFMETADATA file.

    Attributes:
        tags: Global (container) tags, in file order.
        chapters: Chapters, in file order.
    """

    tags: dict[str, str] = field(default_factory=dict)
    chapters: list[MetaChapter] = field(default_factory=list)


def _ffmeta_entries(text: str) -> Iterator[tuple[str, str | None, str]]:
    """Split FFMETADATA text into entries, resolving backslash escapes.

    Yields one of:

    * ``("section", None, name)`` for a ``[NAME]`` header,
    * ``("pair", key, value)`` for a ``key=value`` line.

    Comment lines (starting with ``;`` or ``#``) and blank lines are skipped.
    A backslash escapes the next character, including a newline, which is how
    multi-line values such as long descriptions are stored.
    """
    key: str | None = None
    buf: list[str] = []
    at_line_start = True
    is_comment = False
    i = 0
    n = len(text)

    def finish() -> tuple[str, str | None, str] | None:
        """Turn the accumulated line into an entry (or None if empty)."""
        content = "".join(buf)
        if key is not None:
            return ("pair", key, content)
        if content.startswith("[") and content.endswith("]"):
            return ("section", None, content[1:-1])
        return None

    while i < n:
        ch = text[i]
        if at_line_start:
            at_line_start = False
            is_comment = ch in ";#"
        if ch == "\\" and i + 1 < n:
            if not is_comment:
                buf.append(text[i + 1])  # take the escaped character literally
            i += 2
            continue
        if ch == "\n":
            if not is_comment and (entry := finish()) is not None:
                yield entry
            key, buf, at_line_start, is_comment = None, [], True, False
            i += 1
            continue
        if not is_comment:
            if ch == "=" and key is None:
                key, buf = "".join(buf), []  # first unescaped "=" ends the key
            else:
                buf.append(ch)
        i += 1
    if not is_comment and (entry := finish()) is not None:
        yield entry


def parse_ffmetadata(text: str) -> FFMetadata:
    """Parse the text of an FFMETADATA file.

    Args:
        text: File contents (must start with ``;FFMETADATA1``).

    Returns:
        The parsed tags and chapters. ``[STREAM]`` sections, which m4bright
        does not use, are ignored.

    Raises:
        ValueError: If the header is missing or a chapter is malformed.
    """
    if not text.startswith(";FFMETADATA1"):
        raise ValueError("Not an FFMETADATA file (missing ;FFMETADATA1 header).")
    meta = FFMetadata()
    section = "global"
    raw_chapter: dict[str, str] = {}

    def close_chapter() -> None:
        """Convert the collected chapter fields into a MetaChapter."""
        if section != "CHAPTER":
            return
        try:
            # TIMEBASE is "num/den"; START/END are integer ticks of it.
            tb = Fraction(raw_chapter.pop("TIMEBASE", "1/1000"))
            start = Fraction(int(raw_chapter.pop("START"))) * tb
            end = Fraction(int(raw_chapter.pop("END"))) * tb
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Malformed [CHAPTER] in FFMETADATA: {exc}") from exc
        meta.chapters.append(MetaChapter(start, end, dict(raw_chapter)))

    for kind, key, value in _ffmeta_entries(text):
        if kind == "section":
            close_chapter()
            section, raw_chapter = value, {}
        elif section == "global":
            meta.tags[key] = value  # type: ignore[index]
        elif section == "CHAPTER":
            raw_chapter[key] = value  # type: ignore[index]
    close_chapter()
    return meta


def _ffmeta_escape(text: str) -> str:
    """Escape a key or value for writing to an FFMETADATA file."""
    for ch in _FFMETA_SPECIAL:
        text = text.replace(ch, "\\" + ch)
    return text


def format_ffmetadata(meta: FFMetadata) -> str:
    """Serialise :class:`FFMetadata` to FFMETADATA text.

    All chapters are written with a ``1/1000`` (millisecond) time base; see
    the module docstring for why.

    Args:
        meta: The tags and chapters to write.

    Returns:
        The file contents.
    """
    lines = [";FFMETADATA1"]
    lines += [f"{_ffmeta_escape(k)}={_ffmeta_escape(v)}" for k, v in meta.tags.items()]
    for ch in meta.chapters:
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={round(ch.start * 1000)}",
            f"END={round(ch.end * 1000)}",
        ]
        lines += [f"{_ffmeta_escape(k)}={_ffmeta_escape(v)}" for k, v in ch.tags.items()]
    return "\n".join(lines) + "\n"


def export_ffmetadata(source: Path, dest: Path) -> FFMetadata:
    """Export a file's tags and chapters with ``ffmpeg -f ffmetadata``.

    The raw export is kept at ``dest`` for debugging; the parsed result is
    returned for the pipeline to adjust before writing the final metadata.

    Args:
        source: The input media file.
        dest: Where to write the FFMETADATA text.

    Returns:
        The parsed metadata.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    ffmpeg.run(ffmpeg.ffmpeg_cmd("-i", str(source), "-map_metadata", "0", "-f", "ffmetadata", str(dest)))
    return parse_ffmetadata(dest.read_text(encoding="utf-8"))


def prepare_output_metadata(meta: FFMetadata, note: str) -> FFMetadata:
    """Return a copy of ``meta`` ready to be written into the enhanced file.

    * Stale encoding tags (:data:`STALE_TAGS`) are removed.
    * Empty tags are removed: they carry no information and muxers skip them.
    * ``note`` is added to the ``comment`` tag. An existing comment is kept
      and the note appended on a new line, so no existing tag is overwritten.

    Args:
        meta: Metadata exported from the source file.
        note: Processing note, e.g. ``"Enhanced with m4bright 0.1 (resemble)"``.

    Returns:
        The adjusted metadata (``meta`` itself is not modified).
    """
    tags = {k: v for k, v in meta.tags.items() if k.lower() not in STALE_TAGS and v.strip()}
    existing = tags.get("comment", "").rstrip()
    tags["comment"] = f"{existing}\n\n{note}" if existing else note
    chapters = [MetaChapter(c.start, c.end, dict(c.tags)) for c in meta.chapters]
    return FFMetadata(tags=tags, chapters=chapters)


# --------------------------------------------------------------------------
# Cover art
# --------------------------------------------------------------------------


def extract_cover(book: BookInfo, dest_dir: Path) -> Path | None:
    """Copy the embedded cover picture out of the file, bit for bit.

    Args:
        book: Probe result for the source file.
        dest_dir: Directory to write ``cover.<ext>`` into.

    Returns:
        The cover's path, or None if the file has no cover.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    if book.cover is None:
        return None
    dest = dest_dir / f"cover.{book.cover.extension}"
    # "-c copy" writes the original JPEG/PNG bytes unchanged (no re-encode);
    # "-frames:v 1" because an attached picture is a single-frame stream.
    ffmpeg.run(
        ffmpeg.ffmpeg_cmd(
            "-i", str(book.path), "-map", f"0:{book.cover.index}",
            "-c", "copy", "-frames:v", "1", "-f", "image2", str(dest),
        )
    )
    return dest


# --------------------------------------------------------------------------
# Decoding to raw float32
# --------------------------------------------------------------------------

#: Bytes per sample of the raw working format (float32).
BYTES_PER_SAMPLE = 4


def downmix_filter(channels: int) -> str | None:
    """Return an ffmpeg ``pan`` filter that averages all channels into mono.

    ffmpeg's automatic ``-ac 1`` downmix does not normalise when the output is
    float, so stereo speech (where both channels are nearly identical) would
    come out about 3 dB hotter and could exceed full scale. A plain average
    keeps the level unchanged.

    Args:
        channels: Number of input channels.

    Returns:
        A filter string, or None if the input is already mono.
    """
    if channels <= 1:
        return None
    gain = 1.0 / channels
    terms = "+".join(f"{gain:.6f}*c{i}" for i in range(channels))
    return f"pan=mono|c0={terms}"


def decode_to_raw(
    book: BookInfo,
    dest: Path,
    sample_rate: int,
    *,
    start: float | None = None,
    duration: float | None = None,
) -> int:
    """Decode the audio stream to mono float32 raw samples at ``sample_rate``.

    Args:
        book: Probe result for the source file.
        dest: Output ``.f32`` path.
        sample_rate: Target sample rate (the engine's native rate).
        start: Optional excerpt start in seconds (used by ``preview``).
        duration: Optional excerpt length in seconds.

    Returns:
        The number of samples written.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    args: list[str] = []
    if start is not None:
        # Input seeking (before -i) is fast, and ffmpeg's default accurate
        # seek decodes from the previous packet so the cut is sample-exact.
        args += ["-ss", f"{start:.6f}"]
    if duration is not None:
        args += ["-t", f"{duration:.6f}"]
    args += ["-i", str(book.path), "-map", f"0:{book.audio.index}"]

    filters = [f for f in (downmix_filter(book.audio.channels),) if f]
    if sample_rate != book.audio.sample_rate:
        # libswresample's default windowed-sinc filter is transparent for
        # speech; it runs inside ffmpeg on NEON, far faster than Python.
        filters.append(f"aresample={sample_rate}")
    if filters:
        args += ["-af", ",".join(filters)]
    args += ["-ac", "1", "-c:a", "pcm_f32le", "-f", "f32le", str(dest)]
    ffmpeg.run(ffmpeg.ffmpeg_cmd(*args))
    return dest.stat().st_size // BYTES_PER_SAMPLE


def open_raw(path: Path, mode: str = "r", length: int | None = None) -> np.memmap:
    """Memory-map a raw float32 file as a 1-D NumPy array.

    Pages are loaded lazily by the OS, so mapping a multi-gigabyte book is
    instant and only the chapter being processed occupies memory.

    Args:
        path: The ``.f32`` file.
        mode: ``"r"`` (read-only), ``"r+"`` (read-write) or ``"w+"`` (create).
        length: Number of samples; required when creating with ``"w+"``.

    Returns:
        A float32 memory-mapped array.
    """
    if mode == "w+":
        if length is None:
            raise ValueError("length is required to create a raw file")
        return np.memmap(path, dtype="<f4", mode="w+", shape=(length,))
    return np.memmap(path, dtype="<f4", mode=mode)


# --------------------------------------------------------------------------
# Encoding and muxing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputFormat:
    """How to encode a given output file type.

    Attributes:
        muxer: ffmpeg muxer name passed to ``-f``.
        codec: Audio encoder.
        lossy: Whether ``-b:a`` applies.
        brand: MP4 major brand to write (MP4 family only).
        sample_format: Sample format the encoder needs, if it is not float.
        supports_cover: Whether an attached picture can be embedded.
    """

    muxer: str
    codec: str
    lossy: bool
    brand: str | None = None
    sample_format: str | None = None
    supports_cover: bool = True


def output_format_for(path: Path) -> OutputFormat:
    """Choose the encoder and container for an output path from its suffix.

    Args:
        path: The output file.

    Returns:
        The :class:`OutputFormat` to use.

    Raises:
        ValueError: If the suffix is not supported.
    """
    suffix = path.suffix.lower()
    if suffix in {".m4b", ".m4a", ".mp4"}:
        aac = ffmpeg.best_aac_encoder()
        brand = {".m4b": "M4B ", ".m4a": "M4A "}.get(suffix, "isom")
        # AudioToolbox's encoder only accepts 16-bit integer input.
        return OutputFormat("mp4", aac, True, brand=brand, sample_format="s16" if aac == "aac_at" else None)
    if suffix == ".mp3":
        if not ffmpeg.has_encoder("libmp3lame"):
            raise ValueError("This ffmpeg cannot write MP3 (no LAME encoder); use an .m4a or .m4b output instead.")
        return OutputFormat("mp3", "libmp3lame", True)
    if suffix == ".flac":
        return OutputFormat("flac", "flac", False, sample_format="s32")
    if suffix == ".wav":
        return OutputFormat("wav", "pcm_s24le", False, supports_cover=False)
    raise ValueError(f"Unsupported output format: {suffix!r} (use .m4b, .m4a, .mp3, .flac or .wav)")


def default_bitrate(book: BookInfo) -> int:
    """The default output bit rate: the original's, or 128 kbps if higher.

    Args:
        book: Probe result for the source.

    Returns:
        Bits per second.
    """
    return max(book.audio_bit_rate or 0, 128_000)


def build_encode_command(
    *,
    sample_rate: int,
    metadata_file: Path,
    output: Path,
    channels: int,
    bitrate: int,
    cover: Path | None,
    audio_input: Path | None,
    pre_filters: Iterable[str] = (),
) -> list[str]:
    """Build the ffmpeg command that encodes enhanced audio into the output file.

    Input 0 is the raw mono float32 audio (a file, or stdin when
    ``audio_input`` is None), input 1 the FFMETADATA file and input 2 the
    cover picture.

    Args:
        sample_rate: Sample rate of the raw audio.
        metadata_file: FFMETADATA with the tags and chapters to write.
        output: Output path; its suffix chooses the format.
        channels: Output channel count (the original file's, so players see
            the layout they expect; identical channels cost AAC almost
            nothing thanks to mid/side coding).
        bitrate: Target bit rate for lossy codecs.
        cover: Cover picture to attach, or None.
        audio_input: Raw ``.f32`` audio file, or None to read from stdin.
        pre_filters: Extra filters applied first (e.g. loudness mastering).

    Returns:
        The ffmpeg argument list.
    """
    fmt = output_format_for(output)
    args = [
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1",
        "-i", str(audio_input) if audio_input else "pipe:0",
        "-f", "ffmetadata", "-i", str(metadata_file),
    ]
    attach_cover = cover is not None and fmt.supports_cover
    if attach_cover:
        args += ["-i", str(cover)]

    # Only the audio and the cover are mapped. Tags and chapters come from the
    # FFMETADATA input, so the source's old chapter text track is never copied.
    args += ["-map", "0:a"]
    if attach_cover:
        args += ["-map", "2:v"]
    args += ["-map_metadata", "1", "-map_chapters", "1"]

    filters = list(pre_filters)
    # Rebuild every timestamp from the running sample count. MP4 timing comes
    # from packet timestamps, so a filter whose timestamps drift from its
    # sample count would change the file's duration and the time of
    # everything after the drift. With this, samples are the only truth.
    filters.append(f"asetpts=N/{sample_rate}/TB")
    if channels > 1:
        # Duplicate the mono signal into every original channel.
        filters.append(f"pan={'stereo' if channels == 2 else f'{channels}c'}|"
                       + "|".join(f"c{i}=c0" for i in range(channels)))
    if fmt.sample_format in {"s16", "s32"}:
        # Convert float to integer with triangular (TPDF) dither. Without
        # dither, truncation creates distortion in quiet passages and fades.
        filters.append(f"aresample=osf={fmt.sample_format}:dither_method=triangular")
    if filters:
        args += ["-af", ",".join(filters)]

    if fmt.codec == "aac_at":
        # AudioToolbox rejects bit rates above a per-format ceiling (e.g. 96
        # kbps for 32 kHz mono); clamp to it rather than fail.
        cap = ffmpeg.aac_at_max_bitrate(sample_rate, channels)
        if cap is not None and bitrate > cap:
            log.warning("Bit rate %d kbps is above AudioToolbox's limit for %d Hz/%d ch; using %d kbps",
                        bitrate // 1000, sample_rate, channels, cap // 1000)
            bitrate = cap

    args += ["-c:a", fmt.codec]
    if fmt.lossy:
        args += ["-b:a", str(bitrate)]
    if fmt.codec == "aac_at":
        # Constrained VBR is what Apple's own tools use; quality 0 = best.
        args += ["-aac_at_mode", "cvbr", "-aac_at_quality", "0"]
    elif fmt.codec == "libmp3lame":
        args += ["-id3v2_version", "3"]

    if attach_cover:
        args += ["-c:v", "copy", "-disposition:v:0", "attached_pic"]

    args += ["-f", fmt.muxer]
    if fmt.muxer == "mp4":
        # No "+faststart": the moov index must stay at the end of the file so
        # utils.mp4meta can append the tags ffmpeg cannot write without moving
        # any audio. Local players (Apple Books, Plex, Audiobookshelf) do not
        # need faststart; it only helps progressive HTTP streaming.
        args += ["-brand", fmt.brand or "isom"]
    args.append(str(output))
    return ffmpeg.ffmpeg_cmd(*args)


def encode(
    audio: Path | Iterable[np.ndarray],
    *,
    sample_rate: int,
    metadata_file: Path,
    output: Path,
    channels: int,
    bitrate: int,
    cover: Path | None,
    log_file: Path,
    pre_filters: Iterable[str] = (),
) -> None:
    """Encode enhanced audio and mux it with metadata, chapters and cover.

    Args:
        audio: A raw ``.f32`` file, or an iterable of float32 arrays streamed
            to ffmpeg's stdin (so the output never exists as one big array).
        sample_rate: Sample rate of the audio.
        metadata_file: FFMETADATA file to embed.
        output: Output path.
        channels: Output channel count.
        bitrate: Bit rate for lossy formats (bits per second).
        cover: Cover picture, or None.
        log_file: Where ffmpeg's log is written.
        pre_filters: Extra filters applied before encoding.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    from_file = isinstance(audio, Path)
    cmd = build_encode_command(
        sample_rate=sample_rate, metadata_file=metadata_file, output=output,
        channels=channels, bitrate=bitrate, cover=cover,
        audio_input=audio if from_file else None, pre_filters=pre_filters,
    )
    # stderr goes to a file rather than a pipe: a pipe could fill up while we
    # are busy writing to stdin, and both processes would deadlock.
    with open(log_file, "wb") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL if from_file else subprocess.PIPE, stderr=log)
        try:
            if not from_file:
                assert proc.stdin is not None
                try:
                    for block in audio:  # type: ignore[union-attr]
                        proc.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
                    proc.stdin.close()
                except BrokenPipeError:
                    pass  # ffmpeg exited early; its log (raised below) says why
            proc.wait()
        except BaseException:
            proc.kill()  # e.g. Ctrl-C: do not leave a half-written ffmpeg behind
            proc.wait()
            raise
    if proc.returncode != 0:
        raise ffmpeg.FFmpegError(cmd, proc.returncode, log_file.read_text("utf-8", "replace"))


def extract_excerpt_wav(book: BookInfo, dest: Path, start: float, duration: float) -> None:
    """Write an untouched excerpt of the original audio as a WAV file.

    Used as the "before" half of a preview, so it keeps the original sample
    rate and channel layout (no downmix, no resampling).

    Args:
        book: Probe result for the source.
        dest: Output ``.wav`` path.
        start: Excerpt start in seconds.
        duration: Excerpt length in seconds.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    ffmpeg.run(ffmpeg.ffmpeg_cmd(
        "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(book.path),
        "-map", f"0:{book.audio.index}", "-map_metadata", "-1",
        "-c:a", "pcm_f32le", "-f", "wav", str(dest),
    ))


def write_audio(
    blocks: Iterable[np.ndarray], sample_rate: int, dest: Path, codec: str = "pcm_f32le",
    filters: Iterable[str] = (),
) -> int:
    """Stream mono float32 blocks into an audio file via ffmpeg.

    Args:
        blocks: Audio blocks, in order.
        sample_rate: Their sample rate.
        dest: Output path; the extension picks the container.
        codec: ``"pcm_f32le"`` (32-bit float WAV) or ``"wavpack"`` (lossless,
            bit-exact float32, ~70% of the raw size; used for chapter caches).
        filters: Optional ffmpeg audio filters to apply while writing.

    Returns:
        The number of samples written.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    import tempfile

    filters = list(filters)
    cmd = ffmpeg.ffmpeg_cmd("-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
                            *(["-af", ",".join(filters)] if filters else []), "-c:a", codec, str(dest))
    total = 0
    # stderr goes to a temp file so a full pipe can never deadlock us while
    # we are writing to stdin.
    with tempfile.TemporaryFile() as log_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_file)
        try:
            assert proc.stdin is not None
            try:
                for block in blocks:
                    proc.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
                    total += len(block)
                proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg exited early; its log (raised below) says why
            proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode != 0:
            log_file.seek(0)
            raise ffmpeg.FFmpegError(cmd, proc.returncode, log_file.read().decode("utf-8", "replace"))
    return total


def write_wav(blocks: Iterable[np.ndarray], sample_rate: int, dest: Path) -> int:
    """Stream mono float32 blocks into a 32-bit float WAV file (see :func:`write_audio`)."""
    return write_audio(blocks, sample_rate, dest, "pcm_f32le")


def read_audio(path: Path, sample_rate: int, block_samples: int = 1 << 20) -> Iterator[np.ndarray]:
    """Decode an audio file to mono float32 and yield it in blocks.

    Args:
        path: The file (e.g. a WavPack chapter cache).
        sample_rate: Rate to decode at (the file's own rate for caches).
        block_samples: Samples per yielded block.

    Yields:
        float32 arrays of up to ``block_samples`` samples.

    Raises:
        m4bright.utils.ffmpeg.FFmpegError: If ffmpeg fails.
    """
    import tempfile

    cmd = ffmpeg.ffmpeg_cmd("-i", str(path), "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1")
    with tempfile.TemporaryFile() as log_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log_file, stdin=subprocess.DEVNULL)
        assert proc.stdout is not None
        try:
            while chunk := proc.stdout.read(block_samples * BYTES_PER_SAMPLE):
                yield np.frombuffer(chunk, dtype="<f4")
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode != 0:
            log_file.seek(0)
            raise ffmpeg.FFmpegError(cmd, proc.returncode, log_file.read().decode("utf-8", "replace"))


class SequentialDecoder:
    """Decode a file's audio once, from the start, handing out exact sample counts.

    ffmpeg's seeking in AAC/MP4 streams is *not* sample-accurate (it lands
    hundreds of samples off, by a varying amount), so chapters must not be
    decoded by seeking to them. Instead a single ffmpeg process decodes the
    whole stream in order (mono, at the working rate) and the pipeline reads
    exactly each chapter's samples, discarding chapters it does not need.
    Decoding runs at roughly 2000x real time, so discarding costs nothing.

    The stream is padded with silence at the end (``apad``) so that reads up
    to the container's stated duration always succeed, even when the audio
    stream ends a few milliseconds early. Positions are on the *file's*
    timeline (see ``offset``), which is the timeline chapter times use.

    Use as a context manager::

        with SequentialDecoder(book, 44100) as dec:
            dec.skip(n0)
            dec.read_to_file(n1, path)
    """

    def __init__(self, book: BookInfo, sample_rate: int, offset: int = 0) -> None:
        """Prepare (but do not start) the decoder.

        Args:
            book: Probe result for the source.
            sample_rate: Working sample rate.
            offset: Where decoded sample 0 sits on the file's timeline, in
                samples. Positive: the stream starts late, so the timeline
                begins with that much silence. Negative: the stream starts
                early, so that many decoded samples are dropped.
        """
        self._lead = max(offset, 0)
        self._drop = max(-offset, 0)
        filters = [f for f in (downmix_filter(book.audio.channels),) if f]
        if sample_rate != book.audio.sample_rate:
            filters.append(f"aresample={sample_rate}")
        filters.append("apad")  # endless silence after the real audio
        self._cmd = ffmpeg.ffmpeg_cmd(
            "-i", str(book.path), "-map", f"0:{book.audio.index}", "-af", ",".join(filters),
            "-ac", "1", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self.position = 0  #: samples handed out so far

    def __enter__(self) -> SequentialDecoder:
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      stdin=subprocess.DEVNULL)
        if self._drop:
            self._read_bytes(self._drop * BYTES_PER_SAMPLE)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._proc is not None:
            # apad makes the stream endless, so ffmpeg is always stopped here.
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def _read_bytes(self, nbytes: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None, "use as a context manager"
        data = self._proc.stdout.read(nbytes)
        if len(data) != nbytes:
            raise RuntimeError(f"ffmpeg stopped decoding after {self.position} samples")
        return data

    def blocks(self, n: int, block_samples: int = 1 << 20) -> Iterator[np.ndarray]:
        """Yield the next ``n`` timeline samples as float32 blocks."""
        if n > 0 and self.position < self._lead:
            # Leading silence before the stream's first sample.
            k = min(n, self._lead - self.position)
            yield np.zeros(k, dtype=np.float32)
            self.position += k
            n -= k
        while n > 0:
            k = min(n, block_samples)
            yield np.frombuffer(self._read_bytes(k * BYTES_PER_SAMPLE), dtype="<f4")
            self.position += k
            n -= k

    def skip(self, n: int) -> None:
        """Discard the next ``n`` samples."""
        for _ in self.blocks(n):
            pass

    def read_to_file(self, n: int, dest: Path) -> None:
        """Write the next ``n`` samples to a raw ``.f32`` file (bounded memory)."""
        with open(dest, "wb") as f:
            for block in self.blocks(n):
                f.write(block.tobytes())
