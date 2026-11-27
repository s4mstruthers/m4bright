"""macOS-specific helpers: iCloud Drive files and keeping the Mac awake.

iCloud Drive's "Optimize Mac Storage" evicts large files that have not been
opened recently. The file still appears in Finder with its full size, but its
contents live only in iCloud (the file is flagged ``dataless``). Reading it
makes macOS download it on the fly, which can block a reader such as ffprobe
for minutes with no explanation. m4bright therefore checks for the flag up
front and downloads the file deliberately, with progress, before starting.
"""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path

#: BSD file flag set on iCloud placeholders whose data is not on this Mac.
#: (``SF_DATALESS`` in <sys/stat.h>; Python's ``stat`` module may not define it.)
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)

_CHUNK = 8 << 20


def is_dataless(path: Path) -> bool:
    """Return True if the file's contents are in iCloud but not on this Mac.

    Args:
        path: Any file.
    """
    flags = getattr(os.stat(path), "st_flags", 0)
    return bool(flags & SF_DATALESS)


def ensure_downloaded(path: Path, progress: Callable[[int, int], None] | None = None) -> bool:
    """Make sure an iCloud Drive file's contents are on this Mac.

    Asks iCloud to download the file (``brctl download``) and then reads it
    once from start to end, which waits for the download and leaves the data
    on disk. Files that are already local return immediately.

    Args:
        path: The file to materialise.
        progress: Optional callback ``(bytes_read, total_bytes)``.

    Returns:
        True if a download was needed, False if the file was already local.

    Raises:
        OSError: If the file cannot be read (e.g. offline).
    """
    if not is_dataless(path):
        return False
    # Ask the iCloud daemon to start fetching straight away; reading below
    # would also trigger it, but this is the documented way.
    subprocess.run(["brctl", "download", str(path)], capture_output=True, check=False)
    total = path.stat().st_size
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            done += len(chunk)
            if progress is not None:
                progress(done, total)
    return True
