"""Command-line interface for m4bright (Typer + Rich).

Each command is a thin layer: it validates arguments, calls into the library
modules (``probe``, ``pipeline``, ``mastering``...) and renders the result with
Rich. No audio processing happens in this file.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from m4bright import __version__
from m4bright.probe import BookInfo, probe
from m4bright.utils import ffmpeg

app = typer.Typer(
    name="m4bright",
    help="Studio-quality audiobooks on your Mac: enhance M4B files with local AI, "
    "keeping chapters, metadata and cover art intact.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def format_duration(seconds: float) -> str:
    """Format seconds as ``H:MM:SS.mmm`` (or ``M:SS.mmm`` under an hour).

    Args:
        seconds: A non-negative duration.

    Returns:
        The formatted string, e.g. ``"1:02:03.500"``.
    """
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h}:{m:02d}:{s:02d}.{ms:03d}" if h else f"{m}:{s:02d}.{ms:03d}"


def parse_timestamp(text: str) -> float:
    """Parse ``"SS"``, ``"MM:SS"`` or ``"HH:MM:SS"`` (seconds may be decimal).

    Args:
        text: The timestamp string from the command line.

    Returns:
        The time in seconds.

    Raises:
        typer.BadParameter: If the text is not a valid timestamp.
    """
    try:
        parts = [float(p) for p in text.strip().split(":")]
    except ValueError:
        raise typer.BadParameter(f"Not a timestamp: {text!r} (use SS, MM:SS or HH:MM:SS)") from None
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise typer.BadParameter(f"Not a timestamp: {text!r} (use SS, MM:SS or HH:MM:SS)")
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def _check_ffmpeg() -> None:
    """Exit with an install hint if ffmpeg/ffprobe are missing."""
    try:
        ffmpeg.require_ffmpeg()
    except ffmpeg.FFmpegNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from None


def _ensure_local(book: Path) -> None:
    """Download an iCloud Drive placeholder before working on it (with progress)."""
    from rich.progress import BarColumn, DownloadColumn, Progress, TransferSpeedColumn

    from m4bright.utils.macos import ensure_downloaded, is_dataless

    if not is_dataless(book):
        return
    with Progress("[progress.description]{task.description}", BarColumn(), DownloadColumn(),
                  TransferSpeedColumn(), console=console, transient=True) as progress:
        task = progress.add_task(f"Downloading {book.name} from iCloud", total=book.stat().st_size)
        ensure_downloaded(book, lambda done, total: progress.update(task, completed=done))
    console.print(f"Downloaded {book.name} from iCloud Drive.")


def _version_callback(value: bool) -> None:
    """Print the version and exit when ``--version`` is given."""
    if value:
        console.print(f"m4bright {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    """Run before every command: make sure ffmpeg is installed."""
    _check_ffmpeg()


def _render_info(book: BookInfo) -> None:
    """Print a :class:`BookInfo` as Rich tables."""
    a = book.audio
    summary = Table(show_header=False, box=None, pad_edge=False)
    summary.add_column(style="bold cyan")
    summary.add_column()
    summary.add_row("File", str(book.path))
    summary.add_row("Duration", format_duration(book.duration))
    bitrate = f"{book.audio_bit_rate // 1000} kbps" if book.audio_bit_rate else "unknown"
    layout = {1: "mono", 2: "stereo"}.get(a.channels, f"{a.channels} channels")
    summary.add_row("Audio", f"{a.codec}, {a.sample_rate} Hz, {layout}, {bitrate}")
    summary.add_row(
        "Cover",
        f"yes ({book.cover.codec}, {book.cover.width}x{book.cover.height})" if book.cover else "no",
    )
    summary.add_row("Chapters", str(len(book.chapters)))
    console.print(summary)

    if book.tags:
        tags = Table(title="Tags", title_justify="left", show_lines=False)
        tags.add_column("Key", style="cyan")
        tags.add_column("Value", overflow="fold")
        for key, value in sorted(book.tags.items()):
            # Long descriptions would swamp the terminal; show the start.
            shown = value if len(value) <= 120 else value[:117] + "..."
            tags.add_row(key, shown)
        console.print(tags)

    if book.chapters:
        chapters = Table(title="Chapters", title_justify="left")
        chapters.add_column("#", justify="right", style="dim")
        chapters.add_column("Start", justify="right")
        chapters.add_column("Length", justify="right")
        chapters.add_column("Title", overflow="fold")
        for c in book.chapters:
            chapters.add_row(str(c.index + 1), format_duration(c.start), format_duration(c.duration), c.title)
        console.print(chapters)


@app.command()
def info(
    book: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audiobook or audio file."),
    loudness: bool = typer.Option(
        True, "--loudness/--no-loudness", help="Measure loudness and peaks (decodes the whole file)."
    ),
) -> None:
    """Show duration, format, tags, chapters, cover and loudness of a file."""
    from m4bright.mastering import measure_loudness

    _ensure_local(book)
    book_info = probe(book)
    _render_info(book_info)

    if loudness:
        with console.status("Measuring loudness (decoding the whole file)..."):
            report = measure_loudness(book)
        table = Table(title="Loudness", title_justify="left", show_header=False)
        table.add_column(style="cyan")
        table.add_column(justify="right")
        table.add_row("Integrated loudness", f"{report.integrated_lufs:.1f} LUFS")
        table.add_row("Loudness range", f"{report.loudness_range_lu:.1f} LU")
        table.add_row("RMS level", f"{report.rms_dbfs:.1f} dBFS")
        table.add_row("Sample peak", f"{report.peak_dbfs:.1f} dBFS")
        table.add_row("True peak", f"{report.true_peak_dbtp:.1f} dBTP")
        console.print(table)


def _engine_options(engine: str, strength: float | None, denoise_only: bool,
                    temperature: float | None = None) -> dict:
    """Collect engine-specific options from the shared CLI flags."""
    options: dict = {}
    if engine == "resemble":
        if denoise_only:
            options["denoise_only"] = True
        else:
            options["strength"] = 0.5 if strength is None else strength
            options["temperature"] = 0.2 if temperature is None else temperature
    elif denoise_only or strength is not None or temperature is not None:
        err_console.print(f"[yellow]Note:[/] --strength/--temperature/--denoise-only do not apply "
                          f"to the {engine!r} engine.")
    return options


def _check_choice(value: str, choices: tuple[str, ...]) -> str:
    """Validate an option against a fixed set of choices."""
    if value not in choices:
        raise typer.BadParameter(f"Use one of: {', '.join(choices)}")
    return value


def _render_compliance(report) -> None:  # noqa: ANN001 - mastering.ComplianceReport
    """Print a compliance report as a pass/fail table."""
    table = Table(title=f"{report.preset.upper()} check", title_justify="left")
    table.add_column("Check")
    table.add_column("Measured", justify="right")
    table.add_column("Requirement")
    table.add_column("Result")
    for c in report.checks:
        table.add_row(c.name, f"{c.value:.1f} {c.unit}", c.requirement,
                      "[green]PASS[/]" if c.passed else "[red]FAIL[/]")
    console.print(table)


def _check_treble(value: str) -> str:
    """Validate ``--treble``."""
    from m4bright.mastering import TREBLE_CHOICES

    if value not in TREBLE_CHOICES:
        raise typer.BadParameter(f"Use one of: {', '.join(TREBLE_CHOICES)}")
    return value


def _load_engine(name: str, options: dict, device: str):  # noqa: ANN202 - returns an Enhancer
    """Create and load an engine, showing a progress bar if weights must be downloaded."""
    from rich.progress import BarColumn, DownloadColumn, Progress, TransferSpeedColumn

    from m4bright.engines import create_engine

    with Progress("[progress.description]{task.description}", BarColumn(), DownloadColumn(),
                  TransferSpeedColumn(), console=console, transient=True) as progress:
        task = None

        def on_download(done: int, total: int) -> None:
            nonlocal task
            if task is None:
                task = progress.add_task("Downloading model (first run only)", total=total)
            progress.update(task, completed=done)

        try:
            extra = {"download_progress": on_download} if name == "resemble" else {}
            engine = create_engine(name, **options, **extra)
        except ImportError as exc:
            err_console.print(f"[bold red]Error:[/] {exc}")
            raise typer.Exit(code=2) from None
        with console.status(f"Loading the {name} engine..."):
            engine.load(device)
    return engine


@app.command()
def preview(
    book: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audiobook or audio file."),
    start: str = typer.Option("0", "--start", "-s", help="Excerpt start: SS, MM:SS or HH:MM:SS."),
    duration: float = typer.Option(30.0, "--duration", "-d", min=1.0, help="Excerpt length in seconds."),
    engine: str = typer.Option("resemble", "--engine", "-e", help="Enhancement engine: resemble, clearvoice or identity."),
    strength: float | None = typer.Option(None, "--strength", min=0.0, max=1.0,
                                          help="Denoising strength 0-1 (resemble; default 0.5)."),
    denoise_only: bool = typer.Option(False, "--denoise-only",
                                      help="Only remove noise; skip generative enhancement (safer, faster)."),
    temperature: float | None = typer.Option(None, "--temperature", min=0.0, max=1.0,
                                             help="Generative 'creativity' 0-1 (resemble; default 0.2, lower = closer to the original)."),
    treble: str = typer.Option("full", "--treble", callback=_check_treble,
                               help="High frequencies added by the AI: full, soft (-10 dB) or off (cut at the original's bandwidth)."),
    device: str = typer.Option("auto", "--device", help="auto, mps (Apple GPU) or cpu."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", file_okay=False,
                                           help="Where to write the WAVs (default: next to the book)."),
    play: bool = typer.Option(False, "--play", help="Play before, then after, with afplay."),
) -> None:
    """Enhance a short excerpt and write before/after WAVs to compare by ear."""
    import subprocess

    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeRemainingColumn

    from m4bright.mastering import measure_loudness
    from m4bright.pipeline import EnhanceSettings, preview_excerpt

    _ensure_local(book)
    start_s = parse_timestamp(start)
    options = _engine_options(engine, strength, denoise_only, temperature)
    settings = EnhanceSettings(engine=engine, engine_options=options, device=device, treble=treble)
    loaded = _load_engine(engine, options, device)

    with Progress("[progress.description]{task.description}", BarColumn(), MofNCompleteColumn(),
                  TimeRemainingColumn(), console=console, transient=True) as progress:
        task = progress.add_task("Enhancing excerpt", total=None)
        result = preview_excerpt(
            book, start_s, duration, settings,
            output_dir=output_dir or book.parent, engine=loaded,
            on_window=lambda done, total: progress.update(task, completed=done, total=total),
        )

    table = Table(title="Preview", title_justify="left")
    table.add_column("")
    table.add_column("File", overflow="fold")
    table.add_column("Loudness", justify="right")
    table.add_column("True peak", justify="right")
    for label, path in (("before", result.before), ("after", result.after)):
        loud = measure_loudness(path)
        table.add_row(label, str(path), f"{loud.integrated_lufs:.1f} LUFS", f"{loud.true_peak_dbtp:.1f} dBTP")
    console.print(table)
    console.print(
        f"Processed {format_duration(result.duration)} of audio in {result.processing_seconds:.1f} s "
        f"([bold]{result.realtime_factor:.1f}x real time[/]) with {loaded.name}."
    )

    if play:
        for label, path in (("before", result.before), ("after", result.after)):
            console.print(f"Playing [bold]{label}[/]... (Ctrl-C to skip)")
            try:
                subprocess.run(["afplay", str(path)], check=False)
            except KeyboardInterrupt:
                continue


def parse_chapter_selection(text: str) -> list[int]:
    """Parse a 1-based chapter selection such as ``"1-3,7"`` into 0-based indices.

    Args:
        text: Comma-separated chapter numbers and inclusive ranges.

    Returns:
        Sorted, de-duplicated 0-based indices.

    Raises:
        typer.BadParameter: If the text is malformed.
    """
    indices: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = (int(x) for x in part.split("-", 1))
                if a < 1 or b < a:
                    raise ValueError
                indices.update(range(a - 1, b))
            else:
                n = int(part)
                if n < 1:
                    raise ValueError
                indices.add(n - 1)
        except ValueError:
            raise typer.BadParameter(f"Bad chapter selection {text!r} (use e.g. 1-3,7)") from None
    if not indices:
        raise typer.BadParameter("Empty chapter selection")
    return sorted(indices)


def parse_bitrate(text: str) -> int:
    """Parse ``"128k"``, ``"96000"`` or ``"0.128M"`` into bits per second.

    Raises:
        typer.BadParameter: If the text is malformed or out of range.
    """
    t = text.strip().lower()
    scale = {"k": 1_000, "m": 1_000_000}.get(t[-1:], 1)
    try:
        value = round(float(t[:-1] if scale > 1 else t) * scale)
    except ValueError:
        raise typer.BadParameter(f"Bad bit rate {text!r} (use e.g. 128k)") from None
    if not 16_000 <= value <= 512_000:
        raise typer.BadParameter("Bit rate must be between 16k and 512k")
    return value


@app.command()
def enhance(
    book: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audiobook or audio file."),
    engine: str = typer.Option("resemble", "--engine", "-e", help="Enhancement engine: resemble, clearvoice or identity."),
    strength: float | None = typer.Option(None, "--strength", min=0.0, max=1.0,
                                          help="Denoising strength 0-1 (resemble; default 0.5)."),
    denoise_only: bool = typer.Option(False, "--denoise-only",
                                      help="Only remove noise; skip generative enhancement (safer, faster)."),
    temperature: float | None = typer.Option(None, "--temperature", min=0.0, max=1.0,
                                             help="Generative 'creativity' 0-1 (resemble; default 0.2, lower = closer to the original)."),
    treble: str = typer.Option("full", "--treble", callback=_check_treble,
                               help="High frequencies added by the AI: full, soft (-10 dB) or off (cut at the original's bandwidth)."),
    master: str = typer.Option("acx", "--master", callback=lambda v: _check_choice(v, ("acx", "podcast", "none")),
                               help="Loudness mastering: acx (Audible), podcast or none."),
    bitrate: str | None = typer.Option(None, "--bitrate", help="Output bit rate, e.g. 128k (default: original or 128k, whichever is higher)."),
    chapters: str | None = typer.Option(None, "--chapters", help="Only these chapters, e.g. 1-3,7 (writes a short book)."),
    output: Path | None = typer.Option(None, "--output", "-o", dir_okay=False, help="Output file (default: <name>.enhanced.<ext> next to the input)."),
    keep_temp: bool = typer.Option(False, "--keep-temp", help="Keep the work directory after success."),
    device: str = typer.Option("auto", "--device", help="auto, mps (Apple GPU) or cpu."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug logging on the console."),
) -> None:
    """Enhance a whole book (resumable: re-run the same command after an interruption)."""
    import logging
    import os
    import subprocess
    import time

    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    from m4bright.pipeline import EnhanceSettings, Progress as Update, enhance_file
    from m4bright.verify import VerificationError

    if verbose:
        from rich.logging import RichHandler

        logging.basicConfig(level=logging.DEBUG, handlers=[RichHandler(console=err_console)], format="%(message)s")
        logging.getLogger("m4bright").setLevel(logging.DEBUG)

    _ensure_local(book)
    options = _engine_options(engine, strength, denoise_only, temperature)
    settings = EnhanceSettings(
        engine=engine, engine_options=options, device=device, treble=treble, master=master,
        bitrate=parse_bitrate(bitrate) if bitrate else None,
        output=output, keep_temp=keep_temp,
        chapters=parse_chapter_selection(chapters) if chapters else None,
    )
    loaded = _load_engine(engine, options, device)

    # Keep the Mac awake (but let the display sleep) for as long as we run;
    # `caffeinate -w` exits by itself when our process does.
    caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    columns = (TextColumn("[progress.description]{task.description}"), BarColumn(), TaskProgressColumn(),
               TimeElapsedColumn(), TextColumn("ETA"), TimeRemainingColumn())
    started = time.monotonic()
    reused: list[str] = []
    try:
        with Progress(*columns, console=console, speed_estimate_period=300) as progress:
            overall = progress.add_task("Book", total=None)
            chapter_task = progress.add_task("Preparing", total=1.0)
            # Audio reused from an earlier run is subtracted from the job
            # rather than counted as instant progress, so the ETA reflects
            # the real processing speed.
            reused_seconds = 0.0
            seen: set[int] = set()

            def on_progress(u: Update) -> None:
                nonlocal reused_seconds
                if u.stage == "enhance":
                    if u.cached and u.chapter not in seen:
                        reused.append(u.title)
                        reused_seconds += u.chapter_seconds
                    seen.add(u.chapter)
                    progress.update(overall, total=u.total_seconds - reused_seconds,
                                    completed=u.done_seconds - reused_seconds)
                    progress.update(chapter_task, completed=u.chapter_done, total=1.0,
                                    description=f"Ch {u.chapter}/{u.chapters}: {u.title[:40]}")
                elif u.stage in ("master", "encode", "verify", "check"):
                    total_left = progress.tasks[overall].total or 0
                    progress.update(overall, completed=total_left)
                    progress.update(chapter_task, completed=0.0, total=None,
                                    description={"master": "Measuring loudness for mastering",
                                                 "encode": "Encoding AAC and writing chapters",
                                                 "verify": "Verifying chapters, tags and cover",
                                                 "check": "Checking loudness compliance"}[u.stage])

            result = enhance_file(book, settings, engine=loaded, on_progress=on_progress)
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted.[/] Finished chapters are saved; run the same command again to resume.")
        raise typer.Exit(code=130) from None
    except VerificationError as exc:
        err_console.print(f"[bold red]{exc}[/]\nThe enhanced audio is kept in the work directory; nothing was written.")
        raise typer.Exit(code=1) from None
    finally:
        caffeinate.terminate()

    elapsed = time.monotonic() - started
    info = result.output_info
    console.print(f"[bold green]Done.[/] {result.output}")
    console.print(f"  {format_duration(info.duration)} of audio, {len(info.chapters)} chapters, "
                  f"cover {'kept' if info.cover else 'none'}, verified. Took {format_duration(elapsed)}"
                  + (f" ({len(reused)} chapters reused from an earlier run)." if reused else "."))
    if result.compliance is not None:
        _render_compliance(result.compliance)


@app.command()
def check(
    book: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audio file to check."),
    preset: str = typer.Option("acx", "--preset", "-p", callback=lambda v: _check_choice(v, ("acx", "podcast")),
                               help="acx (Audible: RMS, peak, noise floor) or podcast (-16 LUFS)."),
) -> None:
    """Check loudness, peak and noise floor against ACX or podcast requirements."""
    from m4bright.mastering import check_compliance

    _ensure_local(book)
    with console.status("Measuring (decodes the whole file)..."):
        report = check_compliance(book, preset)
    _render_compliance(report)
    loud = report.loudness
    console.print(f"Integrated loudness {loud.integrated_lufs:.1f} LUFS, loudness range {loud.loudness_range_lu:.1f} LU.")
    if not report.passed:
        raise typer.Exit(code=1)


@app.command(hidden=True)
def serve() -> None:
    """Run the JSON-lines engine worker used by the macOS app."""
    from m4bright.server import main as serve_main

    serve_main()
