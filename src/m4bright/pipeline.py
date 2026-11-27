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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from m4bright import __version__, container
from m4bright.engines import Enhancer, create_engine
from m4bright.probe import BookInfo, probe
from m4bright.utils import mp4meta
from m4bright.segment import CrossfadeCurve, chapter_spans, enhance_span, scale_position
from m4bright.verify import Expected, verify

log = logging.getLogger(__name__)

#: Where work directories live by default.
DEFAULT_WORK_ROOT = Path.home() / "Library" / "Caches" / "m4bright"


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
        window_seconds: Length of the windows fed to the engine.
        overlap_seconds: Overlap between consecutive windows.
        crossfade: Crossfade curve used in the overlaps.
    """

    engine: str = "resemble"
    engine_options: dict[str, Any] = field(default_factory=dict)
    device: str = "auto"
    bitrate: int | None = None
    output: Path | None = None
    keep_temp: bool = False
    work_root: Path = DEFAULT_WORK_ROOT
    window_seconds: float = 30.0
    overlap_seconds: float = 0.5
    crossfade: CrossfadeCurve = "equal_gain"


@dataclass(frozen=True)
class EnhanceResult:
    """What :func:`enhance_file` produced.

    Attributes:
        output: The verified output file.
        work_dir: The work directory (deleted unless ``keep_temp``).
        output_info: Probe result of the output.
    """

    output: Path
    work_dir: Path
    output_info: BookInfo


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


def enhance_file(source: Path, settings: EnhanceSettings, engine: Enhancer | None = None) -> EnhanceResult:
    """Run the full pipeline on one file.

    Args:
        source: The input file. It is only ever read.
        settings: Pipeline options.
        engine: A pre-loaded engine (mainly for tests); created from
            ``settings`` when None.

    Returns:
        An :class:`EnhanceResult` for the verified output.

    Raises:
        ValueError: If the output path would overwrite the input.
        m4bright.verify.VerificationError: If the output fails verification.
        m4bright.utils.ffmpeg.FFmpegError: If an ffmpeg step fails.
    """
    source = Path(source)
    output = Path(settings.output) if settings.output else default_output_path(source)
    if output.resolve() == source.resolve():
        raise ValueError("The output path is the input file; m4bright never overwrites its input.")
    container.output_format_for(output)  # fail fast on an unsupported suffix

    # --- 1. Probe --------------------------------------------------------
    book = probe(source)
    if engine is None:
        engine = create_engine(settings.engine, **settings.engine_options)
        engine.load(settings.device)
    sr = engine.native_sample_rate or book.audio.sample_rate

    work = make_work_dir(source, settings)
    log.info("Work directory: %s", work)

    # --- 2. Extract ------------------------------------------------------
    meta = container.export_ffmetadata(source, work / "source.ffmeta")
    out_meta = container.prepare_output_metadata(meta, _processing_note(engine, settings))
    cover = container.extract_cover(book, work)
    raw_in = work / "audio.f32"
    total = container.decode_to_raw(book, raw_in, sr)
    audio = container.open_raw(raw_in)
    log.info("Decoded %d samples at %d Hz", total, sr)

    # --- 3/4. Segment by chapter, enhance window by window, stitch -------
    # A short warm-up call tells us the engine's output rate before any
    # output is allocated, and triggers one-off GPU kernel compilation so it
    # does not distort the timing of the first real window.
    _, out_sr = engine.enhance(np.zeros(sr // 4, dtype=np.float32), sr)
    out_total = scale_position(total, sr, out_sr)
    raw_out = work / "enhanced.f32"
    enhanced = container.open_raw(raw_out, "w+", out_total)

    window = round(settings.window_seconds * sr)
    overlap = round(settings.overlap_seconds * sr)
    spans = chapter_spans([c.start for c in out_meta.chapters], total, sr)
    for span in spans:
        pos = scale_position(span.start, sr, out_sr)
        for block in enhance_span(audio, span, engine.enhance, sr, window=window, overlap=overlap,
                                  curve=settings.crossfade):
            enhanced[pos:pos + block.shape[0]] = block
            pos += block.shape[0]
        assert pos == scale_position(span.end, sr, out_sr), "chapter length mismatch"

    # --- 5. Length guarantee ---------------------------------------------
    # Every chapter was checked above; check the whole book too.
    assert sum(s.length for s in spans) == total
    enhanced.flush()
    del enhanced  # close the memory map before ffmpeg reads the file

    # --- 7. Encode + remux -----------------------------------------------
    meta_file = work / "output.ffmeta"
    meta_file.write_text(container.format_ffmetadata(out_meta), encoding="utf-8")
    bitrate = settings.bitrate or container.default_bitrate(book)
    # Write beside the destination under a hidden name, then rename: the
    # rename is atomic, so a crash never leaves a half-written book that
    # looks finished.
    partial = output.with_name(f".{output.stem}.partial{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    container.encode(
        raw_out, sample_rate=out_sr, metadata_file=meta_file, output=partial,
        channels=book.audio.channels, bitrate=bitrate, cover=cover,
        log_file=work / "encode.log",
    )

    # --- 8. Verify -------------------------------------------------------
    try:
        out_info = probe(partial)
        if container.output_format_for(output).muxer == "mp4":
            # Add the tags ffmpeg's muxer could not write (sort-order and
            # freeform iTunes atoms), then probe again for verification.
            missing = {k: v for k, v in out_meta.tags.items() if k.lower() not in out_info.tags}
            if missing:
                log.info("Writing %d tag(s) ffmpeg cannot: %s", len(missing), ", ".join(missing))
                mp4meta.add_tags(partial, missing)
                out_info = probe(partial)
        expected = Expected(out_meta, duration=out_total / out_sr, has_cover=cover is not None)
        verify(out_info, expected, check_tags=output.suffix.lower() != ".wav")
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, output)

    if not settings.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    return EnhanceResult(output=output, work_dir=work, output_info=probe(output))
