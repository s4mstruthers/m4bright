"""Vendored Apple MLX port of Resemble Enhance (speech denoising + enhancement).

Provenance
----------
* Model and method: Resemble AI, https://github.com/resemble-ai/resemble-enhance
  (MIT licence).
* MLX port: https://huggingface.co/multimodalart/resemble-enhance-mlx (MIT),
  vendored from revision ``1edb76415d18554f6e35f13edf9c22e33c47ce7d``.

The port's code is vendored (rather than downloaded and executed at run time)
so that it is reviewed, pinned and versioned with m4bright. Only the weights
are downloaded, and they are checked against a pinned SHA-256.

Local modifications (everything else is the upstream code, unchanged):

* ``serial.py``: the checkpoint loader only rebuilds classes defined inside
  this package. Upstream would import any module named in the checkpoint's
  metadata, which a tampered weights file could abuse.
* ``lcfm.py``: ``scipy.optimize.fsolve`` (one scalar root-find) is replaced
  by a small bisection, removing the SciPy dependency.
* ``infer.py``: the SciPy resampler is removed; m4bright decodes audio at the
  model's 44.1 kHz with ffmpeg, so input is always at the native rate.
* ``lvc.py``: the location-variable convolution's ``einsum`` is rewritten
  as a batched matrix multiply (bit-identical, ~13x faster on Apple GPUs).
* ``vocoder.py`` / ``lcfm.py``: intermediate results are evaluated per
  vocoder block and per ODE step, which cuts peak memory several-fold so
  30-second windows fit comfortably on a 16 GB Mac.
* Imports use this package's name instead of ``resemble_enhance_mlx``.
"""

from .infer import WAV_RATE, load

__all__ = ["WAV_RATE", "load"]
