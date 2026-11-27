"""Speech-enhancement engines: the common interface and the engine registry.

Every engine implements :class:`Enhancer`. Engines that need heavy optional
dependencies (MLX, PyTorch, model weights) are imported lazily by
:func:`create_engine`, so ``m4bright info`` stays fast and the core package
installs without them.
"""

from __future__ import annotations

import importlib
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Enhancer(Protocol):
    """Interface every enhancement engine implements.

    Attributes:
        name: Registry name, e.g. ``"resemble"``.
        native_sample_rate: The rate the model was trained at. Audio is
            decoded at this rate so the engine never has to resample. ``0``
            means "any rate" (the identity engine).
    """

    name: str
    native_sample_rate: int

    def load(self, device: str) -> None:
        """Load model weights onto a device.

        Args:
            device: ``"auto"``, ``"mps"`` (Apple GPU) or ``"cpu"``.
        """
        ...

    def enhance(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Enhance one mono window of audio.

        Args:
            audio: 1-D float32 samples in [-1, 1].
            sr: Sample rate of ``audio``.

        Returns:
            ``(enhanced, out_sr)``. The pipeline pads or trims the result to
            exactly ``round(len(audio) * out_sr / sr)`` samples.
        """
        ...


class IdentityEnhancer:
    """An engine that returns its input unchanged.

    It exists so the full decode/segment/stitch/encode/verify pipeline can be
    tested in seconds, without downloading a model.
    """

    name = "identity"
    native_sample_rate = 0  # works at the source's own rate

    def load(self, device: str) -> None:
        """Nothing to load."""

    def enhance(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Return a copy of ``audio`` at the same rate."""
        return np.array(audio, dtype=np.float32, copy=True), sr


#: Engine name -> "module:ClassName". Modules are imported on first use.
_REGISTRY: dict[str, str] = {
    "identity": "m4bright.engines:IdentityEnhancer",
    "resemble": "m4bright.engines.resemble:ResembleEnhancer",
    "clearvoice": "m4bright.engines.clearvoice:ClearVoiceEnhancer",
}


def available_engines() -> list[str]:
    """Return the names of all registered engines (installed or not)."""
    return list(_REGISTRY)


def create_engine(name: str, **options: Any) -> Enhancer:
    """Instantiate an engine by name.

    Args:
        name: A registry name from :func:`available_engines`.
        **options: Engine-specific settings, e.g. ``strength=0.5``.

    Returns:
        An unloaded engine instance; call :meth:`Enhancer.load` next.

    Raises:
        ValueError: If the name is unknown.
        ImportError: If the engine's optional dependencies are not installed
            (the message says which ``pip install`` extra to use).
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown engine {name!r}. Choose from: {', '.join(_REGISTRY)}")
    module_name, class_name = _REGISTRY[name].split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"The {name!r} engine needs extra packages: pip install 'm4bright[{name}]'  ({exc})"
        ) from exc
    return getattr(module, class_name)(**options)
