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
