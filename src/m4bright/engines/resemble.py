"""Resemble Enhance engine, running on Apple's MLX framework.

Resemble Enhance (Resemble AI, MIT licence) has two parts:

* a **denoiser**: a U-Net that predicts a spectral mask to remove background
  noise. It only subtracts, so it cannot invent sounds.
* a **generative enhancer**: a latent conditional flow-matching model that
  regenerates a clean, full-bandwidth (44.1 kHz) mel spectrogram, then a
  UnivNet vocoder that turns it back into a waveform. This restores clarity
  and high frequencies lost to low-bit-rate encoding, but, being generative,
  it can occasionally alter or invent sounds.

Options:

* ``strength`` (0–1) is the model's ``lambd``: how much of the *denoised*
  signal conditions the enhancer (0 = enhance the original without
  denoising, 1 = enhance the fully denoised signal).
* ``temperature`` (0–1) is the flow-matching model's prior temperature
  (upstream ``tau``; upstream default 0.5, m4bright default 0.2): lower values
  follow the input more closely and sound clearer and calmer; higher values
  are more "creative". 0.2 was preferred in listening tests on a 64 kbps book.
* ``denoise_only`` runs the denoiser alone, at full effect (``strength``
  does not apply): the conservative choice, and about 6× faster.

The model runs on the Apple GPU through MLX (a vendored, optimised copy of the
MLX port lives in :mod:`m4bright.engines._resemble_mlx`). Because MLX uses
unified memory, audio and weights are never copied between CPU and GPU.
"""

from __future__ import annotations

import logging
import os
import zlib
from collections.abc import Callable

import numpy as np

from m4bright import models

log = logging.getLogger(__name__)

#: Measured on an M5 (10-core GPU) with m4bright's optimised MLX code: peak
#: memory of the full model is about BASE + PER_SECOND * window_seconds.
_MEM_BASE_GB = 1.4
_MEM_PER_SECOND_GB = 0.34

#: Fraction of physical RAM a window may use; the rest stays free for macOS,
#: ffmpeg and other apps so nothing is pushed into swap.
_RAM_BUDGET = 0.30

#: Samples of silence appended to each window, as upstream inference does,
#: so the vocoder's final frame is complete; trimmed off afterwards.
_TAIL_PAD = 441


def physical_memory_bytes() -> int:
    """Return the Mac's physical RAM in bytes."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def recommended_window_seconds(ram_bytes: int | None = None) -> float:
    """Choose the longest window that fits comfortably in this Mac's memory.

    The model is fully convolutional with a short receptive field, so window
    length barely affects quality (each window still overlaps its neighbours)
    and speed is flat from 10 s upwards. What it does affect is peak memory,
    which grows linearly with window length.

    Args:
        ram_bytes: Physical memory; detected when None.

    Returns:
        Window length in seconds, between 8 and 30.
    """
    ram_gb = (ram_bytes or physical_memory_bytes()) / 2**30
    seconds = (ram_gb * _RAM_BUDGET - _MEM_BASE_GB) / _MEM_PER_SECOND_GB
    return float(min(30.0, max(8.0, round(seconds))))


class ResembleEnhancer:
    """Resemble Enhance on MLX. Implements :class:`m4bright.engines.Enhancer`.

    Args:
        strength: Denoiser strength (the model's ``lambd``), 0–1.
        temperature: Prior temperature of the generative model (``tau``), 0–1.
        denoise_only: Run only the denoiser (no generative enhancement).
        download_progress: Optional ``(done, total)`` callback used if the
            weights need downloading on first use.
    """

    name = "resemble"
    native_sample_rate = 44100

    def __init__(
        self,
        strength: float = 0.5,
        temperature: float = 0.2,
        denoise_only: bool = False,
        download_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must be between 0 and 1, got {strength}")
        if not 0.0 <= temperature <= 1.0:
            raise ValueError(f"temperature must be between 0 and 1, got {temperature}")
        self.strength = float(strength)
        self.temperature = float(temperature)
        self.denoise_only = bool(denoise_only)
        self._download_progress = download_progress
        self._model = None
        self._mx = None

    @property
    def recommended_window_seconds(self) -> float:
        """Window length suited to this Mac's memory (see module function)."""
        return recommended_window_seconds()

    def load(self, device: str = "auto") -> None:
        """Download the weights if needed and load the model.

        Args:
            device: ``"auto"`` or ``"mps"`` for the Apple GPU (MLX's Metal
                backend), ``"cpu"`` for the CPU.

        Raises:
            ImportError: If MLX is not installed.
            ValueError: For an unknown device.
            m4bright.models.ModelDownloadError: If the download fails.
        """
        import mlx.core as mx

        from m4bright.engines import _resemble_mlx

        if device in ("auto", "mps", "gpu"):
            if not mx.metal.is_available():
                log.warning("Metal GPU not available; running Resemble Enhance on the CPU (slow).")
                mx.set_default_device(mx.cpu)
            else:
                mx.set_default_device(mx.gpu)
        elif device == "cpu":
            mx.set_default_device(mx.cpu)
        else:
            raise ValueError(f"Unknown device {device!r} (use auto, mps or cpu)")

        # MLX keeps freed GPU buffers in a cache for reuse. Unbounded, that
        # cache grows to many GB on long runs; 1 GB keeps reuse benefits
        # without squeezing the rest of the system on a 16 GB Mac.
        mx.set_cache_limit(1 << 30)

        path = models.ensure_model(models.RESEMBLE_MLX, self._download_progress)
        self._model = _resemble_mlx.load(str(path), lambd=self.strength)
        self._model.lcfm.eval_tau = self.temperature
        self._mx = mx

    def configure(self, strength: float | None = None, temperature: float | None = None,
                  denoise_only: bool | None = None) -> None:
        """Change settings of a loaded engine without reloading the weights.

        Used by the app's tuning lab to render variants in quick succession.

        Args:
            strength: New denoiser strength (0–1), or None to keep.
            temperature: New prior temperature (0–1), or None to keep.
            denoise_only: New mode, or None to keep.

        Raises:
            ValueError: If a value is out of range.
        """
        if strength is not None:
            if not 0.0 <= strength <= 1.0:
                raise ValueError("strength must be between 0 and 1")
            self.strength = float(strength)
        if temperature is not None:
            if not 0.0 <= temperature <= 1.0:
                raise ValueError("temperature must be between 0 and 1")
            self.temperature = float(temperature)
        if denoise_only is not None:
            self.denoise_only = bool(denoise_only)
        if self._model is not None:
            self._model.lambd = self.strength
            self._model.lcfm.eval_tau = self.temperature

    def enhance(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Enhance (or only denoise) one mono window at 44.1 kHz.

        Mirrors upstream ``resemble_enhance.inference`` for a single chunk:
        scale the window to peak 1, pad, run the model, trim, and restore the
        original peak level.

        The generative stages draw random noise. The random seed is derived
        from the window's own samples, so the same audio always gives the
        same result: previews are repeatable, and a resumed run matches an
        uninterrupted one.

        Args:
            audio: 1-D float32 samples.
            sr: Must be 44100 (the pipeline decodes at ``native_sample_rate``).

        Returns:
            ``(enhanced, 44100)`` with ``len(enhanced) == len(audio)``.

        Raises:
            RuntimeError: If :meth:`load` was not called.
            ValueError: If ``sr`` is not 44100.
        """
        if self._model is None or self._mx is None:
            raise RuntimeError("ResembleEnhancer.load() must be called before enhance()")
        if sr != self.native_sample_rate:
            raise ValueError(f"Resemble Enhance needs {self.native_sample_rate} Hz audio, got {sr} Hz")
        mx = self._mx
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        n = audio.shape[0]
        if n == 0:
            return audio.copy(), sr

        peak = float(np.abs(audio).max())
        peak = max(peak, 1e-7)  # digital silence: avoid dividing by zero
        x = mx.array(np.pad(audio / peak, (0, _TAIL_PAD)))

        mx.random.seed(zlib.crc32(audio.tobytes()))
        if self.denoise_only:
            y = self._model.denoiser(x[None])
        else:
            y = self._model(x)
        out = np.asarray(y)[0][:n] * peak
        return out.astype(np.float32, copy=False), sr
