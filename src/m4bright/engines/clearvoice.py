"""ClearVoice engine: MossFormer2 enhancement followed by MossFormer2 super-resolution.

ClearerVoice-Studio (Alibaba Speech Lab, Apache-2.0) recommends chaining two
48 kHz models for noisy speech:

1. ``MossFormer2_SE_48K``: predicts a spectral mask that removes noise and
   reverberation (subtractive, like a very good denoiser).
2. ``MossFormer2_SR_48K``: a transformer plus a HiFi-GAN-style vocoder that
   regenerates the high frequencies a low-bit-rate encode threw away. Its
   ``bandwidth_sub`` step keeps the *original* low band and only substitutes
   the generated high band, which limits how much it can change the voice.

Both run under PyTorch on the Apple GPU (MPS), falling back to the CPU.

Integration notes (from reading clearvoice 0.1.2's source):

* Weights are fetched with ``huggingface_hub``, but only the files the loader
  reads, pinned to exact revisions. ClearVoice's own downloader would fetch
  the whole SR repository, including a 1.7 GB training-state file, and into a
  directory *relative to the current working directory*.
* ClearVoice's loader silently skips weights whose names or shapes do not
  match. We verify that every parameter was loaded, so a mismatch fails loudly
  instead of producing output from random weights.
* The SR tensor path in ``decode_one_audio_mossformer2_sr_48k`` squeezes the
  batch axis away and then indexes it, so we call its three stages (mel, two
  networks, ``bandwidth_sub``) directly.
* ClearVoice's long-audio branch is never used: m4bright feeds windows
  shorter than ClearVoice's 20 s one-pass limit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from m4bright.models import MODELS_DIR

log = logging.getLogger(__name__)

#: Model name -> (pinned revision, files the loader needs).
_MODELS = {
    "MossFormer2_SE_48K": ("eff8c97925c8bec812af707814b3e5d777fd4503",
                           ["last_best_checkpoint", "last_best_checkpoint.pt"]),
    "MossFormer2_SR_48K": ("39eb1f25ea84f5e0315ade9ac0070fff216fc690",
                           ["last_best_checkpoint", "last_best_checkpoint_m.pt", "last_best_checkpoint_g.pt"]),
}


def _download(name: str, progress: Callable[[str], None] | None = None) -> Path:
    """Fetch one model's needed files (pinned) and return its directory."""
    from huggingface_hub import hf_hub_download

    revision, files = _MODELS[name]
    dest = MODELS_DIR / "clearvoice" / f"{name}-{revision[:8]}"
    for filename in files:
        if not (dest / filename).is_file():
            if progress is not None:
                progress(f"Downloading {name}/{filename} (first run only)")
            hf_hub_download(repo_id=f"alibabasglab/{name}", filename=filename, revision=revision, local_dir=dest)
    return dest


class ClearVoiceEnhancer:
    """MossFormer2 SE → SR at 48 kHz. Implements :class:`m4bright.engines.Enhancer`.

    Args:
        super_resolution: Run the SR stage after enhancement (default True,
            as the model authors recommend for noisy speech).
        download_progress: Optional callback receiving status messages
            while weights download on first use.
    """

    name = "clearvoice"
    native_sample_rate = 48000
    #: ClearVoice decodes up to 20 s in one pass; stay well inside that.
    recommended_window_seconds = 15.0

    def __init__(self, super_resolution: bool = True,
                 download_progress: Callable[[str], None] | None = None, **_: object) -> None:
        self.super_resolution = bool(super_resolution)
        self._progress = download_progress
        self._se = None
        self._sr = None
        self._torch = None

    @staticmethod
    def _build(task: str, name: str, checkpoint_dir: Path, device: str):  # noqa: ANN205 - clearvoice model
        """Construct a ClearVoice model the way its ``network_wrapper`` does,
        but with an absolute checkpoint directory and an explicit device."""
        import torch
        from clearvoice import networks
        from clearvoice.network_wrapper import network_wrapper

        wrapper = network_wrapper()
        wrapper.model_name = name
        (wrapper.load_args_se if task == "speech_enhancement" else wrapper.load_args_sr)()
        wrapper.args.task = task
        wrapper.args.network = name
        wrapper.args.checkpoint_dir = str(checkpoint_dir)
        model = getattr(networks, f"CLS_{name}")(wrapper.args)

        target = torch.device("mps") if device in ("auto", "mps") and torch.backends.mps.is_available() \
            else torch.device("cpu")
        modules = model.model if isinstance(model.model, torch.nn.ModuleList) else [model.model]
        for m in modules:
            m.to(target).eval()
        model.device = target
        return model

    @staticmethod
    def _check_loaded(model, checkpoint_dir: Path) -> None:  # noqa: ANN001
        """Fail if ClearVoice's loader silently skipped any weights."""
        import torch

        files = (checkpoint_dir / "last_best_checkpoint").read_text().split()
        modules = model.model if isinstance(model.model, torch.nn.ModuleList) else [model.model]
        keys = ("mossformer", "generator") if len(modules) == 2 else ("model",)
        for module, filename, key in zip(modules, files, keys):
            ckpt = torch.load(checkpoint_dir / filename, map_location="cpu", weights_only=True)
            ckpt = ckpt.get(key, ckpt)
            names = {k.replace("module.", "") for k in ckpt}
            missing = [k for k in module.state_dict() if k.replace("module.", "") not in names]
            if missing:
                raise RuntimeError(f"{model.name}: {len(missing)} weights were not loaded (e.g. {missing[:3]})")

    def load(self, device: str = "auto") -> None:
        """Download (first run) and load both models.

        Args:
            device: ``"auto"``/``"mps"`` for the Apple GPU, ``"cpu"`` for the CPU.

        Raises:
            ImportError: If clearvoice/torch are not installed.
        """
        import torch

        se_dir = _download("MossFormer2_SE_48K", self._progress)
        self._se = self._build("speech_enhancement", "MossFormer2_SE_48K", se_dir, device)
        self._check_loaded(self._se, se_dir)
        if self.super_resolution:
            sr_dir = _download("MossFormer2_SR_48K", self._progress)
            self._sr = self._build("speech_super_resolution", "MossFormer2_SR_48K", sr_dir, device)
        self._torch = torch
        log.info("ClearVoice loaded on %s", self._se.device)

    def enhance(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Enhance (and super-resolve) one mono window at 48 kHz.

        Args:
            audio: 1-D float32 samples in [-1, 1].
            sr: Must be 48000.

        Returns:
            ``(enhanced, 48000)`` with ``len(enhanced) == len(audio)``.
        """
        if self._se is None or self._torch is None:
            raise RuntimeError("ClearVoiceEnhancer.load() must be called before enhance()")
        if sr != self.native_sample_rate:
            raise ValueError(f"ClearVoice needs {self.native_sample_rate} Hz audio, got {sr} Hz")
        from clearvoice.utils.decode_batch import bandwidth_sub, decode_one_audio_mossformer2_se_48k, get_mel

        torch = self._torch
        n = len(audio)
        if n == 0:
            return np.zeros(0, dtype=np.float32), sr
        x = np.asarray(audio, dtype=np.float32)[None, :]
        # inference_mode: no autograd bookkeeping (ClearVoice's batch decode
        # does not disable it, which wastes memory on long windows).
        with torch.inference_mode():
            enhanced = decode_one_audio_mossformer2_se_48k(self._se.model, self._se.device, x, self._se.args)
            enhanced = np.asarray(enhanced, dtype=np.float32).reshape(1, -1)[:, :n]
            # SR on (near-)silence: bandwidth_sub measures a 0 Hz bandwidth
            # and cannot build its crossover filter, and there is no high
            # band to restore anyway, so the enhanced audio is kept as is.
            if self._sr is not None and np.abs(enhanced).max() > 1e-4:
                mel = get_mel(torch.from_numpy(enhanced).float(), self._sr.args)
                features = self._sr.model[0](mel.to(self._sr.device))
                generated = self._sr.model[1](features).reshape(-1).float().cpu().numpy()
                generated = generated[:n] if len(generated) >= n else np.pad(generated, (0, n - len(generated)))
                try:
                    out = bandwidth_sub(enhanced[0], generated)
                except ValueError as exc:  # degenerate bandwidth estimate
                    log.debug("Skipping super-resolution for this window: %s", exc)
                    out = enhanced[0]
            else:
                out = enhanced[0]
        return np.asarray(out, dtype=np.float32)[:n], sr
