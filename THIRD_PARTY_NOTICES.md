# Third-party notices

m4bright is MIT-licensed. It uses, downloads or bundles the following
third-party software and model weights. Each remains under its own licence.

## AI models

| Component | Used by | Licence | Source |
|---|---|---|---|
| Resemble Enhance (model, method, weights) | `resemble` engine | MIT, © 2023 Resemble AI | https://github.com/resemble-ai/resemble-enhance |
| resemble-enhance-mlx (MLX port and converted weights) | `resemble` engine; code vendored in `src/m4bright/engines/_resemble_mlx` with the modifications listed in its `__init__.py` | MIT | https://huggingface.co/multimodalart/resemble-enhance-mlx (revision `1edb7641`) |
| ClearerVoice-Studio (`clearvoice` package) | `clearvoice` engine | Apache-2.0, © Alibaba Speech Lab | https://github.com/modelscope/ClearerVoice-Studio |
| MossFormer2_SE_48K, MossFormer2_SR_48K weights | `clearvoice` engine (downloaded on first use) | Apache-2.0 | https://huggingface.co/alibabasglab |

The weights are downloaded on first use, not distributed with m4bright.

## Libraries

| Library | Licence | Notes |
|---|---|---|
| NumPy | BSD-3-Clause | |
| MLX | MIT, © Apple Inc. | Apple GPU inference |
| Typer | MIT | CLI |
| Rich | MIT | Terminal output |
| PyTorch, torchaudio | BSD-3-Clause | `clearvoice` engine only |
| librosa | ISC | `clearvoice` engine only |
| einops | MIT | `clearvoice` engine only |
| rotary-embedding-torch | MIT | `clearvoice` engine only |
| huggingface_hub | Apache-2.0 | `clearvoice` engine only (weight download) |
| soundfile, pydub, joblib, tqdm, torchinfo, yamlargparse | BSD/MIT-style | `clearvoice` engine only |

## FFmpeg

The command-line tool uses the system `ffmpeg`/`ffprobe` (e.g. from Homebrew),
which is not distributed with m4bright.

The macOS app bundles `ffmpeg` and `ffprobe` executables built from the
official, unmodified FFmpeg 9.0.2 source release under the **GNU LGPL v2.1 or
later** (no GPL or non-free components). They are separate programs that
m4bright runs as subprocesses. `scripts/build-ffmpeg.sh` reproduces them
exactly (source URL, version and configure options are in the script); the
source is available at https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz.
FFmpeg is a trademark of Fabrice Bellard. LGPL text:
https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html
