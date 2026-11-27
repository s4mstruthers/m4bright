"""Thin, well-behaved wrappers around the system ``ffmpeg`` and ``ffprobe``.

m4bright never links against FFmpeg libraries directly; it drives the command
line tools with :mod:`subprocess`. Keeping every invocation in this module
means there is one place that:

* checks the binaries exist (with a helpful ``brew install ffmpeg`` hint),
* runs commands without a shell (no quoting bugs, no injection),
* turns a non-zero exit into a readable :class:`FFmpegError` that carries the
  tail of ffmpeg's log, and
* detects optional capabilities such as Apple's AudioToolbox AAC encoder.
"""

from __future__ import annotations

import functools
import platform
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

#: Shown whenever ffmpeg or ffprobe is missing. Homebrew's build is the one we
#: recommend because it includes the ``aac_at`` (AudioToolbox) encoder.
INSTALL_HINT = "Install it with Homebrew:  brew install ffmpeg"

#: How many lines of ffmpeg's stderr to include in error messages. ffmpeg logs
#: a banner and stream summary first, so the useful error is near the end.
_STDERR_TAIL_LINES = 25


class FFmpegNotFoundError(RuntimeError):
    """Raised when ``ffmpeg`` or ``ffprobe`` is not on the ``PATH``."""


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg/ffprobe command exits with a non-zero status.

    Attributes:
        cmd: The argument list that was run.
        returncode: The process exit status.
        stderr: The full captured standard error output.
    """

    def __init__(self, cmd: Sequence[str], returncode: int, stderr: str) -> None:
        self.cmd = list(cmd)
        self.returncode = returncode
        self.stderr = stderr
        tail = "\n".join(stderr.strip().splitlines()[-_STDERR_TAIL_LINES:])
        super().__init__(
            f"{Path(cmd[0]).name} failed with exit code {returncode}.\n"
            f"Command: {' '.join(cmd)}\n--- last lines of output ---\n{tail}"
        )


@functools.cache
def find_binary(name: str) -> str:
    """Return the absolute path of an ffmpeg-family binary.

    Args:
        name: ``"ffmpeg"`` or ``"ffprobe"``.

    Returns:
        The absolute path found on ``PATH``.

    Raises:
        FFmpegNotFoundError: If the binary is not installed.
    """
    path = shutil.which(name)
    if path is None:
        raise FFmpegNotFoundError(f"`{name}` was not found on your PATH. {INSTALL_HINT}")
    return path


def require_ffmpeg() -> None:
    """Check that both ``ffmpeg`` and ``ffprobe`` are available.

    Called once at CLI start-up so the user gets the install hint immediately
    rather than half-way through a multi-hour job.

    Raises:
        FFmpegNotFoundError: If either binary is missing.
    """
    find_binary("ffmpeg")
    find_binary("ffprobe")


def ffmpeg_cmd(*args: str) -> list[str]:
    """Build an ffmpeg argument list with m4bright's standard flags.

    ``-hide_banner`` and ``-nostdin`` keep the log short and stop ffmpeg from
    swallowing keystrokes (including Ctrl-C handling) from our terminal.
    ``-y`` overwrites outputs: every output path we pass is one we created.

    Args:
        *args: The remaining ffmpeg arguments.

    Returns:
        The full argument list, starting with the ffmpeg path.
    """
    return [find_binary("ffmpeg"), "-hide_banner", "-nostdin", "-y", *args]


def run(
    cmd: Sequence[str], *, input_bytes: bytes | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[bytes]:
    """Run a command to completion, capturing stdout and stderr.

    Args:
        cmd: Argument list (never a shell string).
        input_bytes: Optional bytes to feed to the process's stdin.
        timeout: Seconds to wait before giving up (None = no limit).

    Returns:
        The completed process; ``stdout``/``stderr`` are bytes.

    Raises:
        FFmpegError: If the process exits with a non-zero status.
        TimeoutError: If ``timeout`` expires.
    """
    try:
        proc = subprocess.run(
            list(cmd),
            input=input_bytes,
            stdin=None if input_bytes is not None else subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{Path(cmd[0]).name} did not finish within {timeout:g} s") from None
    if proc.returncode != 0:
        raise FFmpegError(cmd, proc.returncode, proc.stderr.decode("utf-8", "replace"))
    return proc


@functools.cache
def available_encoders() -> frozenset[str]:
    """Return the names of all encoders the installed ffmpeg supports.

    Returns:
        A frozen set such as ``{"aac", "aac_at", "libmp3lame", ...}``.
    """
    out = run([find_binary("ffmpeg"), "-hide_banner", "-encoders"]).stdout.decode()
    names: set[str] = set()
    started = False
    for line in out.splitlines():
        # The list starts after a line of dashes; each entry looks like
        # " A..... aac_at   aac (AudioToolbox) (codec aac)".
        if line.strip().startswith("------"):
            started = True
            continue
        parts = line.split()
        if started and len(parts) >= 2:
            names.add(parts[1])
    return frozenset(names)


def has_encoder(name: str) -> bool:
    """Return True if ffmpeg was built with the given encoder.

    Args:
        name: Encoder name, e.g. ``"aac_at"``.
    """
    return name in available_encoders()


def best_aac_encoder() -> str:
    """Pick the best available AAC encoder.

    Apple's AudioToolbox encoder (``aac_at``) is noticeably cleaner than
    ffmpeg's native ``aac`` at audiobook bitrates and runs on Apple's optimised
    codec path, so it is preferred whenever ffmpeg was built with it.

    Returns:
        ``"aac_at"`` or ``"aac"``.
    """
    return "aac_at" if has_encoder("aac_at") else "aac"


@functools.cache
def aac_at_max_bitrate(sample_rate: int, channels: int) -> int | None:
    """Ask AudioToolbox for the highest AAC bit rate it allows at this format.

    Apple's encoder limits the bit rate by sample rate (for example 96 kbps
    for 32 kHz mono) and, in constrained-VBR mode, fails outright instead of
    clamping. The limits are not documented, so we measure them: encode 50 ms
    of silence at an impossible bit rate in CBR mode and read the value
    AudioToolbox says it is "changing to". The answer is cached.

    Args:
        sample_rate: Output sample rate.
        channels: Output channel count.

    Returns:
        The maximum bit rate in bits/s, or None if no limit was reported.
    """
    cmd = ffmpeg_cmd(
        "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl={'mono' if channels == 1 else 'stereo'}",
        "-t", "0.05", "-af", "aresample=osf=s16", "-c:a", "aac_at",
        "-aac_at_mode", "cbr", "-b:a", "10000000", "-f", "null", "-",
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    match = re.search(r"changing to (\d+)", proc.stderr.decode("utf-8", "replace"))
    return int(match.group(1)) if match else None


def is_apple_silicon() -> bool:
    """Return True when running natively on an Apple Silicon Mac.

    Note this is False under Rosetta, where Python reports ``x86_64``; in that
    case MLX and the MPS backend are unavailable and we fall back to the CPU.
    """
    return platform.system() == "Darwin" and platform.machine() == "arm64"
