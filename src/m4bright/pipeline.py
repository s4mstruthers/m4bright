"""Orchestrate the enhancement of one file: probe → extract → enhance → encode → verify.

The pipeline owns the *work directory*, a per-job folder under
``~/Library/Caches/m4bright`` that holds the decoded audio, the metadata, the
cover and the enhanced audio. Caches is the macOS location for regenerable
data: it is never synced to iCloud, never backed up by Time Machine, and
macOS may reclaim it when the disk is full.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from dataclasses import dataclass, field, replace
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from m4bright import __version__, container
from m4bright.engines import Enhancer, create_engine
from m4bright.probe import BookInfo, probe
from m4bright.utils import mp4meta
from m4bright.segment import CrossfadeCurve, Span, chapter_spans, enhance_span, quiet_split_points, scale_position
from m4bright.verify import Expected, verify

log = logging.getLogger(__name__)

#: Where work directories live by default (override with M4BRIGHT_WORK_ROOT,
#: which the test suite uses to keep the real cache untouched).
DEFAULT_WORK_ROOT = Path(os.environ.get("M4BRIGHT_WORK_ROOT") or Path.home() / "Library" / "Caches" / "m4bright")


@dataclass
class EnhanceSettings:
    """Options for :func:`enhance_file`.

    Attributes:
        engine: Engine registry name.
        engine_options: Engine-specific options (e.g. ``strength``).
        device: ``"auto"``, ``"mps"`` or ``"cpu"``.
        bitrate: Output bit rate in bits/s; None means the default.
        output: Output path; None means ``<name>.enhanced.<ext>`` beside the input.
        keep_temp: Keep the work directory after success.
        work_root: Parent of the work directory.
        window_seconds: Length of the windows fed to the engine; None uses
            the engine's recommendation for this Mac's memory (or 30 s).
        overlap_seconds: Overlap between consecutive windows.
        crossfade: Crossfade curve used in the overlaps.
        chapters: 0-based indices of chapters to process (for testing);
            None processes the whole book.
        treble: High-frequency control applied when encoding (see
            :func:`m4bright.mastering.treble_filters`). Not part of the cache
            key, so it can be changed without re-running the engine.
        master: Loudness preset (``"acx"``, ``"podcast"`` or ``"none"``),
            also applied at encode time.
    """

    engine: str = "resemble"
    engine_options: dict[str, Any] = field(default_factory=dict)
    device: str = "auto"
    bitrate: int | None = None
    output: Path | None = None
    keep_temp: bool = False
    work_root: Path = DEFAULT_WORK_ROOT
    window_seconds: float | None = None
    overlap_seconds: float = 0.5
    crossfade: CrossfadeCurve = "equal_gain"
    chapters: list[int] | None = None
    treble: str = "full"
    master: str = "acx"


@dataclass(frozen=True)
class EnhanceResult:
    """What :func:`enhance_file` produced.

    Attributes:
        output: The verified output file.
        work_dir: The work directory (deleted unless ``keep_temp``).
        output_info: Probe result of the output.
        compliance: Loudness compliance of the output (None if not mastered).
    """

    output: Path
    work_dir: Path
    output_info: BookInfo
    compliance: Any = None


def resolve_settings(settings: EnhanceSettings, engine: Enhancer) -> EnhanceSettings:
    """Fill in settings that depend on the engine (currently the window length).

    Args:
        settings: User settings, possibly with ``window_seconds=None``.
        engine: The engine that will run.

    Returns:
        A copy of ``settings`` with every value concrete.
    """
    if settings.window_seconds is None:
        window = float(getattr(engine, "recommended_window_seconds", 30.0))
        settings = replace(settings, window_seconds=window)
    return settings


def default_output_path(source: Path) -> Path:
    """Return ``<name>.enhanced.<ext>`` next to ``source``.

    Args:
        source: The input file.

    Returns:
        The default output path.
    """
    return source.with_name(f"{source.stem}.enhanced{source.suffix.lower()}")


def job_key(source: Path, settings: EnhanceSettings) -> str:
    """A short hash identifying (input file, engine, settings).

    The file is identified by absolute path, size and modification time, which
    is instant to compute (hashing gigabytes of audio would not be) and changes
    whenever the file does.

    Args:
        source: The input file.
        settings: The enhancement settings.

    Returns:
        A 16-character hex digest.
    """
    st = source.stat()
    ident = repr((
        str(source.resolve()), st.st_size, st.st_mtime_ns,
        settings.engine, sorted(settings.engine_options.items()),
        settings.window_seconds, settings.overlap_seconds, settings.crossfade, __version__,
    ))
    return hashlib.sha256(ident.encode()).hexdigest()[:16]


def make_work_dir(source: Path, settings: EnhanceSettings) -> Path:
    """Create (or reuse) the work directory for this job.

    Args:
        source: The input file.
        settings: The enhancement settings.

    Returns:
        The work directory path.
    """
    # A readable prefix makes the folder easy to recognise in Finder.
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.stem)[:40]
    work = settings.work_root / f"{safe_stem}-{job_key(source, settings)}"
    work.mkdir(parents=True, exist_ok=True)
    return work


def _processing_note(engine: Enhancer, settings: EnhanceSettings) -> str:
    """Text appended to the output's ``comment`` tag."""
    opts = ", ".join(f"{k}={v}" for k, v in sorted(settings.engine_options.items()))
    return f"Enhanced with m4bright {__version__} (engine: {engine.name}{'; ' + opts if opts else ''})"


@dataclass(frozen=True)
class Progress:
    """A progress update from :func:`enhance_file` (for the CLI or the app).

    Attributes:
        stage: ``"prepare"``, ``"enhance"``, ``"master"``, ``"encode"``,
            ``"verify"``, ``"check"`` or ``"done"``.
        chapter: 1-based position of the current chapter among those processed.
        chapters: Number of chapters being processed.
        title: Current chapter title.
        chapter_done: Fraction (0-1) of the current chapter finished.
        done_seconds: Seconds of audio finished across all chapters.
        total_seconds: Seconds of audio to process in total.
        cached: True if the current chapter was reused from a previous run.
        chapter_seconds: Length of the current chapter in seconds.
    """

    stage: str
    chapter: int = 0
    chapters: int = 0
    title: str = ""
    chapter_done: float = 0.0
    done_seconds: float = 0.0
    total_seconds: float = 0.0
    cached: bool = False
    chapter_seconds: float = 0.0


ProgressCallback = Callable[[Progress], None]

#: Chapters longer than this are processed (and cached) in parts, cut at
#: quiet moments, so an interruption never loses more than ~15 minutes of work.
MAX_PART_SECONDS = 15 * 60

#: Cached enhanced audio (WavPack float) is roughly this fraction of raw float32.
_CACHE_RATIO = 0.75


class JobInProgressError(RuntimeError):
    """Raised when the same book and settings are already being processed."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised before starting when the work or output disk is too full."""


def _check_disk_space(work: Path, output: Path, out_samples: int, chapter_samples: int, bitrate: int,
                      duration: float) -> None:
    """Fail early (not hours in) if the job cannot fit on disk.

    Needed: the chapter caches (~75% of raw float32), the largest decoded
    chapter, and the encoded output, plus 10% headroom.
    """
    cache = out_samples * 4 * _CACHE_RATIO + chapter_samples * 4
    out = bitrate / 8 * duration
    for path, need in ((work, cache), (output.parent, out)):
        free = shutil.disk_usage(path).free
        if free < need * 1.1:
            raise InsufficientDiskSpaceError(
                f"Not enough free space on the disk holding {path}: need about "
                f"{need * 1.1 / 1e9:.1f} GB, {free / 1e9:.1f} GB free."
            )


def _retimed(meta: container.FFMetadata, spans: list[Span], selected: list[int], sr: int) -> container.FFMetadata:
    """Metadata for a subset of chapters, laid end to end from time 0."""
    from fractions import Fraction

    chapters = []
    t = Fraction(0)
    for i in selected:
        length = Fraction(spans[i].length, sr)
        chapters.append(container.MetaChapter(t, t + length, dict(meta.chapters[i].tags)))
        t += length
    return container.FFMetadata(tags=dict(meta.tags), chapters=chapters)


def timeline(book: BookInfo, sr: int) -> tuple[int, int]:
    """Where the audio sits on the file's timeline, in samples at ``sr``.

    Chapter times are measured on the file's timeline, which starts at 0.
    The audio stream usually starts at 0 too, but some files start it later
    (The Diary of a CEO's audio starts at 0.050 s). The output reproduces
    that timeline exactly: the lead-in becomes silence, so every chapter
    keeps both its time *and* its position in the audio.

    Args:
        book: Probe result for the source.
        sr: Working sample rate.

    Returns:
        ``(offset, total)``: the timeline position of the first decoded sample
        (negative if the stream starts before 0), and the timeline length,
        from 0 to the end of the audio.
    """
    from fractions import Fraction

    offset = round(Fraction(repr(book.audio.start_time)) * sr)
    # ffprobe measures the format duration from the format's start time.
    end = Fraction(repr(book.start_time)) + Fraction(repr(book.duration))
    return offset, round(end * sr)


def with_source_chapters(meta: container.FFMetadata, book: BookInfo) -> container.FFMetadata:
    """Use the chapter times stored in the file, not ffmpeg's re-based export.

    ``ffmpeg -f ffmetadata`` moves chapters onto ffmpeg's output timeline,
    which begins at the audio's start, so in a file whose audio starts at
    0.05 s every exported chapter is 50 ms early. ffprobe reports the times
    actually stored in the file; those are kept, along with the exported
    chapter tags.

    Args:
        meta: Metadata exported by :func:`container.export_ffmetadata`.
        book: Probe result for the same file.

    Returns:
        ``meta`` with chapter times replaced by the file's own.
    """
    from fractions import Fraction

    chapters = []
    for i, c in enumerate(book.chapters):
        tags = dict(meta.chapters[i].tags) if i < len(meta.chapters) else {}
        tags.setdefault("title", c.title)
        chapters.append(container.MetaChapter(Fraction(repr(c.start)), Fraction(repr(c.end)), tags))
    return container.FFMetadata(tags=dict(meta.tags), chapters=chapters)


def _treble_filters_for(book: BookInfo, treble: str, sr: int, work: Path,
                        excerpt: np.ndarray | None = None) -> list[str]:
    """Build the treble filters, measuring the original bandwidth if needed.

    For ``treble="off"`` the original recording's bandwidth is estimated from
    up to two minutes of audio from the middle of the book (or from
    ``excerpt`` when given, as in previews).
    """
    from m4bright.mastering import estimate_bandwidth, treble_filters

    if treble != "off":
        return treble_filters(treble)
    if excerpt is None:
        raw = work / "bandwidth.f32"
        start = max(0.0, book.duration / 2 - 60)
        container.decode_to_raw(book, raw, sr, start=start, duration=min(120.0, book.duration))
        excerpt = np.array(container.open_raw(raw))
        raw.unlink(missing_ok=True)
    bandwidth = estimate_bandwidth(excerpt, sr)
    log.info("Estimated original bandwidth: %.0f Hz", bandwidth)
    return treble_filters("off", bandwidth)


def enhance_file(
    source: Path,
    settings: EnhanceSettings,
    engine: Enhancer | None = None,
    on_progress: ProgressCallback | None = None,
) -> EnhanceResult:
    """Run the full pipeline on one file, resuming any earlier interrupted run.

    Each chapter is decoded on its own, enhanced window by window and saved
    to a lossless cache file in the work directory. A re-run with the same
    input and settings finds the work directory again (it is keyed by a hash
    of both) and skips every chapter already cached.

    Args:
        source: The input file. It is only ever read.
        settings: Pipeline options.
        engine: A pre-loaded engine (mainly for tests); created from
            ``settings`` when None.
        on_progress: Optional callback receiving :class:`Progress` updates.

    Returns:
        An :class:`EnhanceResult` for the verified output.

    Raises:
        ValueError: If the output would overwrite the input or the chapter
            selection is invalid.
        InsufficientDiskSpaceError: If the job cannot fit on disk.
        JobInProgressError: If another process is running the same job.
        m4bright.verify.VerificationError: If the output fails verification.
        m4bright.utils.ffmpeg.FFmpegError: If an ffmpeg step fails.
    """

    report = on_progress or (lambda p: None)
    source = Path(source)
    output = Path(settings.output) if settings.output else default_output_path(source)
    if output.resolve() == source.resolve():
        raise ValueError("The output path is the input file; m4bright never overwrites its input.")
    out_format = container.output_format_for(output)  # fails fast on an unsupported suffix

    # --- 1. Probe --------------------------------------------------------
    report(Progress("prepare"))
    book = probe(source)
    if engine is None:
        engine = create_engine(settings.engine, **settings.engine_options)
        engine.load(settings.device)
    sr = engine.native_sample_rate or book.audio.sample_rate
    settings = resolve_settings(settings, engine)

    work = make_work_dir(source, settings)
    # One run per job: the CLI and the app compute the same work directory
    # for the same book and settings, so a second run would redo (and race
    # on) the same chapters. flock is released automatically if we crash.
    import fcntl

    lock = open(work / ".lock", "w")  # noqa: SIM115 - held for the whole run
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise JobInProgressError(
            f"{source.name} is already being enhanced with these settings by another m4bright process."
        ) from None
    log_handler = logging.FileHandler(work / "m4bright.log", encoding="utf-8")
    log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root_logger = logging.getLogger("m4bright")
    root_logger.addHandler(log_handler)
    if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    try:
        return _enhance_in(work, source, output, out_format, book, engine, sr, settings, report)
    finally:
        root_logger.removeHandler(log_handler)
        log_handler.close()
        lock.close()


def _enhance_in(work, source, output, out_format, book, engine, sr, settings, report):  # noqa: ANN001, ANN202, PLR0913
    """Body of :func:`enhance_file`, run with file logging set up."""
    import json
    from fractions import Fraction

    log.info("m4bright %s: %s -> %s", __version__, source, output)
    log.info("Work directory: %s; settings: %s", work, settings)

    # --- 2. Extract metadata and cover ------------------------------------
    meta = container.export_ffmetadata(source, work / "source.ffmeta")
    full_meta = container.prepare_output_metadata(meta, _processing_note(engine, settings))
    cover = container.extract_cover(book, work)

    # --- 3. Plan: chapter spans over the file's timeline -----------------
    offset, total = timeline(book, sr)
    full_meta = with_source_chapters(full_meta, book)
    spans = chapter_spans([c.start for c in full_meta.chapters], total, sr)
    if settings.chapters is None:
        selected = list(range(len(spans)))
        out_meta = full_meta
    else:
        bad = [i + 1 for i in settings.chapters if not 0 <= i < len(spans)]
        if bad or not settings.chapters:
            raise ValueError(f"Chapter selection {bad or '(empty)'} is out of range 1-{len(spans)}")
        selected = sorted(set(settings.chapters))
        out_meta = _retimed(full_meta, spans, selected, sr)

    # Warm-up: learn the engine's output rate and compile GPU kernels once.
    _, out_sr = engine.enhance(np.zeros(sr // 4, dtype=np.float32), sr)
    out_lengths = {i: scale_position(spans[i].end, sr, out_sr) - scale_position(spans[i].start, sr, out_sr)
                   for i in selected}
    out_total = sum(out_lengths.values())
    bitrate = settings.bitrate or container.default_bitrate(book)
    _check_disk_space(work, output, out_total, max(spans[i].length for i in selected), bitrate, out_total / out_sr)

    # --- 4. Enhance chapter by chapter (resumable) ------------------------
    window = round(settings.window_seconds * sr)
    overlap = round(settings.overlap_seconds * sr)
    max_part = round(MAX_PART_SECONDS * sr)
    total_seconds = sum(spans[i].length for i in selected) / sr
    done_seconds = 0.0
    part_files: list[Path] = []

    # One decoder streams the book in order; chapters are read exactly
    # (see SequentialDecoder for why we never seek).
    with container.SequentialDecoder(book, sr, offset) as decoder:
        for pos, idx in enumerate(selected, start=1):
            span = spans[idx]
            title = full_meta.chapters[idx].title if full_meta.chapters else book.path.stem
            marker = work / f"ch{idx:04d}.json"
            info = dict(stage="enhance", chapter=pos, chapters=len(selected), title=title,
                        total_seconds=total_seconds, chapter_seconds=span.length / sr)

            if marker.exists():
                done = json.loads(marker.read_text())
                files = [work / f for f in done["parts"]]
                if done.get("samples") == out_lengths[idx] and all(f.exists() for f in files):
                    part_files += files
                    done_seconds += span.length / sr
                    report(Progress(chapter_done=1.0, done_seconds=done_seconds, cached=True, **info))
                    log.info("Chapter %d (%s): reusing cached result", idx + 1, title)
                    continue

            report(Progress(chapter_done=0.0, done_seconds=done_seconds, **info))
            if span.length == 0:
                marker.write_text(json.dumps({"parts": [], "samples": 0}))
                continue

            # Decode exactly this chapter's samples (skipping anything before it).
            raw = work / "chapter.f32"
            decoder.skip(span.start - decoder.position)
            decoder.read_to_file(span.length, raw)
            audio = container.open_raw(raw)
            cuts = quiet_split_points(audio, max_part, search=10 * sr, frame=sr // 20) if span.length > max_part else []
            bounds = [0, *cuts, span.length]
            names = []
            chapter_start_time = done_seconds
            for j, (a, b) in enumerate(zip(bounds, bounds[1:])):
                name = f"ch{idx:04d}.p{j:02d}.wv"
                names.append(name)
                dest = work / name
                if dest.exists():
                    done_seconds = chapter_start_time + b / sr
                    continue

                def on_window(done: int, n: int, a: int = a, b: int = b) -> None:
                    # Progress within this part, mapped onto the chapter/book.
                    pos_s = (a + (b - a) * done / n) / sr
                    report(Progress(chapter_done=pos_s * sr / span.length,
                                    done_seconds=chapter_start_time + pos_s, **info))

                tmp = dest.with_name(dest.stem + ".tmp.wv")
                blocks = enhance_span(audio, Span(j, a, b), engine.enhance, sr, window=window, overlap=overlap,
                                      curve=settings.crossfade, on_window=on_window, origin=span.start)
                written = container.write_audio(blocks, out_sr, tmp, codec="wavpack")
                expected = scale_position(span.start + b, sr, out_sr) - scale_position(span.start + a, sr, out_sr)
                assert written == expected, f"part length {written} != {expected}"
                os.replace(tmp, dest)  # atomic: a part file only exists when complete
                done_seconds = chapter_start_time + b / sr
            del audio
            raw.unlink(missing_ok=True)
            marker.write_text(json.dumps({"parts": names, "samples": out_lengths[idx]}))
            part_files += [work / n for n in names]
            log.info("Chapter %d (%s) done", idx + 1, title)

    # --- 5/7. Encode + remux, streaming the cached chapters ---------------
    report(Progress("encode", done_seconds=total_seconds, total_seconds=total_seconds))
    base_filters = _treble_filters_for(book, settings.treble, sr, work)
    preset = measured = None
    if settings.master != "none":
        # --- 6. Mastering, pass one: measure the enhanced audio ----------
        from m4bright import mastering

        preset = mastering.PRESETS[settings.master]
        report(Progress("master", done_seconds=total_seconds, total_seconds=total_seconds))
        measured = mastering.measure_stream_for_loudnorm(
            (b for f in part_files for b in container.read_audio(f, out_sr)), out_sr, preset, base_filters)
        log.info("Loudness before mastering: %.1f LUFS, %.1f dBTP", measured.input_i, measured.input_tp)
        if not mastering.is_masterable(measured):
            log.warning("Audio is silent or nearly silent (%.1f LUFS); skipping loudness mastering",
                        measured.input_i)
            preset = measured = None
        report(Progress("encode", done_seconds=total_seconds, total_seconds=total_seconds))
    meta_file = work / "output.ffmeta"
    meta_file.write_text(container.format_ffmetadata(out_meta), encoding="utf-8")

    # Write beside the destination under a hidden name, then rename: the
    # rename is atomic, so a crash never leaves a half-written book that
    # looks finished.
    partial = output.with_name(f".{output.stem}.partial{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)

    def encode_and_verify(filters: list[str]) -> None:
        """Encode the cached chapters into ``partial``, add tags, verify."""
        streamed = 0

        def cached_audio():  # noqa: ANN202 - generator of float32 blocks
            nonlocal streamed
            for f in part_files:
                for block in container.read_audio(f, out_sr):
                    streamed += block.shape[0]
                    yield block

        container.encode(
            cached_audio(), sample_rate=out_sr, metadata_file=meta_file, output=partial,
            channels=book.audio.channels, bitrate=bitrate, cover=cover, log_file=work / "encode.log",
            pre_filters=filters,
        )
        # Length guarantee: exactly the planned number of samples went in.
        if streamed != out_total:
            raise RuntimeError(f"Encoded {streamed} samples, expected {out_total}")

        # --- 8. Verify -------------------------------------------------
        report(Progress("verify", done_seconds=total_seconds, total_seconds=total_seconds))
        out_info = probe(partial)
        if out_format.muxer == "mp4":
            # Add the tags ffmpeg's muxer could not write (sort-order and
            # freeform iTunes atoms), then probe again for verification.
            missing = {k: v for k, v in out_meta.tags.items() if k.lower() not in out_info.tags}
            if missing:
                log.info("Writing %d tag(s) ffmpeg cannot: %s", len(missing), ", ".join(missing))
                mp4meta.add_tags(partial, missing)
                out_info = probe(partial)
        expected = Expected(out_meta, duration=out_total / out_sr, has_cover=cover is not None)
        verify(out_info, expected, check_tags=output.suffix.lower() != ".wav")

    try:
        if preset is None:
            encode_and_verify(base_filters)
        else:
            # --- 6b. Mastering, pass two, with a true-peak feedback loop ---
            # Lossy encoding creates new peaks when the file is decoded (1-2
            # dB on speech is common), so the limiter's ceiling is checked
            # against the *encoded* file's true peak and lowered by the
            # overshoot if needed. Each retry is a re-encode (about a minute
            # for a long book); the AI step is never repeated.
            from m4bright import mastering

            ceiling = preset.true_peak_dbtp - mastering.TRUE_PEAK_MARGIN_DB
            for attempt in range(1, mastering.MAX_PEAK_ATTEMPTS + 1):
                encode_and_verify(base_filters + mastering.master_filters(preset, measured, ceiling))
                if out_format.lossy is False:
                    break  # lossless output: the limiter's ceiling holds exactly
                report(Progress("check", done_seconds=total_seconds, total_seconds=total_seconds))
                peak = mastering.measure_loudness(partial).true_peak_dbtp
                log.info("Encoded true peak %.2f dBTP with limiter at %.2f dBFS (attempt %d)", peak, ceiling, attempt)
                if peak <= preset.true_peak_dbtp or attempt == mastering.MAX_PEAK_ATTEMPTS:
                    break
                ceiling -= (peak - preset.true_peak_dbtp) + 0.2
                report(Progress("encode", done_seconds=total_seconds, total_seconds=total_seconds))
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, output)
    log.info("Wrote and verified %s", output)

    compliance = None
    if settings.master != "none":
        from m4bright.mastering import check_compliance

        report(Progress("check", done_seconds=total_seconds, total_seconds=total_seconds))
        compliance = check_compliance(output, settings.master)
        for c in compliance.checks:
            log.info("%s: %.1f %s (%s) %s", c.name, c.value, c.unit, c.requirement, "PASS" if c.passed else "FAIL")

    if not settings.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    report(Progress("done", done_seconds=total_seconds, total_seconds=total_seconds))
    return EnhanceResult(output=output, work_dir=work, output_info=probe(output), compliance=compliance)


# --------------------------------------------------------------------------
# Preview
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PreviewResult:
    """Files written by :func:`preview_excerpt`.

    Attributes:
        before: The original excerpt as the engine received it (mono, working rate).
        after: The enhanced excerpt (mono, engine output rate).
        start: Actual excerpt start in seconds.
        duration: Actual excerpt length in seconds.
        processing_seconds: Wall-clock time spent in the engine.
    """

    before: Path
    after: Path
    start: float
    duration: float
    processing_seconds: float

    @property
    def realtime_factor(self) -> float:
        """Seconds of audio processed per second of wall-clock time."""
        return self.duration / self.processing_seconds if self.processing_seconds > 0 else float("inf")


def _preview_tag(engine: Enhancer, settings: EnhanceSettings) -> str:
    """A short, filename-safe description of the engine settings."""
    opts = settings.engine_options
    if opts.get("denoise_only"):
        return f"{engine.name} denoise-only"
    parts = [engine.name]
    if "strength" in opts:
        parts.append(f"strength {opts['strength']:g}")
    if "temperature" in opts:
        parts.append(f"temp {opts['temperature']:g}")
    if settings.treble != "full":
        parts.append(f"treble {settings.treble}")
    return " ".join(parts)


def preview_excerpt(
    source: Path,
    start: float,
    duration: float,
    settings: EnhanceSettings,
    *,
    output_dir: Path,
    engine: Enhancer | None = None,
    on_window: Callable[[int, int], None] | None = None,
) -> PreviewResult:
    """Enhance a short excerpt and write "before" and "after" WAV files.

    The excerpt goes through exactly the same decode → window → enhance →
    stitch path as a full book, so what you hear is what ``enhance`` makes
    (before loudness mastering and AAC encoding).

    Args:
        source: The audiobook.
        start: Excerpt start in seconds.
        duration: Excerpt length in seconds.
        settings: Engine and windowing settings (output options are ignored).
        output_dir: Where to write the WAV files.
        engine: A loaded engine; created from ``settings`` when None.
        on_window: Progress callback ``(windows_done, windows_total)``.

    Returns:
        The written files and timing.

    Raises:
        ValueError: If ``start`` is beyond the end of the file or ``duration``
            is not positive.
    """
    import tempfile
    import time

    from m4bright.segment import Span

    book = probe(source)
    if duration <= 0:
        raise ValueError("duration must be positive")
    if start >= book.duration:
        raise ValueError(f"start ({start:.1f}s) is beyond the end of the file ({book.duration:.1f}s)")
    duration = min(duration, book.duration - start)

    if engine is None:
        engine = create_engine(settings.engine, **settings.engine_options)
        engine.load(settings.device)
    settings = resolve_settings(settings, engine)
    sr = engine.native_sample_rate or book.audio.sample_rate

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{int(start // 60):02d}m{start % 60:04.1f}s+{duration:g}s"
    base = f"{source.stem} [{stamp}]"
    before = output_dir / f"{base} before.wav"
    after = output_dir / f"{base} after ({_preview_tag(engine, settings)}).wav"

    settings.work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=settings.work_root, prefix="preview-") as tmp:
        raw = Path(tmp) / "excerpt.f32"
        n = container.decode_to_raw(book, raw, sr, start=start, duration=duration)
        audio = container.open_raw(raw)
        # "Before" is written from exactly the samples the engine receives
        # (mono, working rate), so the two files line up sample for sample
        # and an A/B switch compares like with like.
        container.write_wav([np.asarray(audio)], sr, before)
        # Warm-up (not timed): compiles GPU kernels and reports the output rate.
        _, out_sr = engine.enhance(np.zeros(sr // 4, dtype=np.float32), sr)
        window = round(settings.window_seconds * sr)
        overlap = round(settings.overlap_seconds * sr)
        t0 = time.perf_counter()
        blocks = enhance_span(audio, Span(0, 0, n), engine.enhance, sr, window=window, overlap=overlap,
                              curve=settings.crossfade, on_window=on_window)
        filters = _treble_filters_for(book, settings.treble, sr, Path(tmp), excerpt=np.array(audio))
        container.write_audio(blocks, out_sr, after, filters=filters)
        elapsed = time.perf_counter() - t0
        del audio
    return PreviewResult(before, after, start, n / sr, elapsed)

