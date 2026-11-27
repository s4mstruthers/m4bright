"""Download and cache AI model weights.

Weights are downloaded once, verified against a pinned SHA-256 and kept in
``~/Library/Application Support/m4bright/models``. Application Support
(rather than Caches) is used because macOS may purge Caches when disk space is
low, which would trigger a surprise 700 MB re-download. After the first
download m4bright runs fully offline.

Only the Python standard library is used (``urllib``), so no Hugging Face
client library is needed.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

#: Where downloaded weights live.
MODELS_DIR = Path.home() / "Library" / "Application Support" / "m4bright" / "models"

#: Read/write size for streaming downloads and hashing.
_CHUNK = 1 << 20


@dataclass(frozen=True)
class ModelFile:
    """A pinned, checksummed model file.

    Attributes:
        name: Directory name under :data:`MODELS_DIR` (includes the revision).
        filename: File name on disk.
        url: Download URL (pinned to an exact repository revision).
        sha256: Expected SHA-256 of the file contents.
        size: Expected size in bytes.
    """

    name: str
    filename: str
    url: str
    sha256: str
    size: int

    @property
    def path(self) -> Path:
        """Where the file is (or will be) stored."""
        return MODELS_DIR / self.name / self.filename


#: Resemble Enhance converted for MLX (fp16 safetensors, MIT licence).
RESEMBLE_MLX = ModelFile(
    name="resemble-enhance-mlx-1edb7641",
    filename="resemble-enhance-mlx.safetensors",
    url=(
        "https://huggingface.co/multimodalart/resemble-enhance-mlx/resolve/"
        "1edb76415d18554f6e35f13edf9c22e33c47ce7d/resemble-enhance-mlx.safetensors"
    ),
    sha256="1ba78f711191bf8294afe91527c52f7801e72b62129fc15ca3fb0d385cee5136",
    size=709_908_425,
)


class ModelDownloadError(RuntimeError):
    """Raised when a model cannot be downloaded or fails verification."""


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, reading it in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(model: ModelFile, progress: Callable[[int, int], None] | None = None) -> Path:
    """Return the path to a model file, downloading and verifying it if needed.

    An existing file is trusted if its size matches (hashing 700 MB on every
    start-up would add seconds); a fresh download is always hashed. Downloads
    go to a ``.part`` file and are renamed only after verification, so an
    interrupted download never leaves a corrupt model in place.

    Args:
        model: The model to fetch.
        progress: Optional callback ``(bytes_done, bytes_total)``.

    Returns:
        The local path of the verified file.

    Raises:
        ModelDownloadError: On network failure or checksum mismatch.
    """
    dest = model.path
    if dest.is_file() and dest.stat().st_size == model.size:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    done = 0
    try:
        request = urllib.request.Request(model.url, headers={"User-Agent": "m4bright"})
        with urllib.request.urlopen(request, timeout=60) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length") or model.size)
            while chunk := resp.read(_CHUNK):
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise ModelDownloadError(f"Could not download {model.filename}: {exc}") from exc

    if h.hexdigest() != model.sha256 or done != model.size:
        part.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"{model.filename} failed verification (sha256 {h.hexdigest()}, {done} bytes); "
            "the download may be corrupt. Please try again."
        )
    os.replace(part, dest)
    return dest
