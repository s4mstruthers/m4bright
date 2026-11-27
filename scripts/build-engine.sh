#!/usr/bin/env bash
# Build the self-contained Python engine that ships inside m4bright.app.
#
#   scripts/build-engine.sh            # -> build/engine (or ~/Library/Developer/m4bright/engine)
#
# Contents: Python 3.11, NumPy linked to Apple Accelerate, MLX, m4bright
# itself, and a minimal LGPL FFmpeg built from source by build-ffmpeg.sh (about
# 10 MB, versus ~200 MB for a general-purpose build), so the app can be
# distributed. Python packages come from conda-forge and PyPI.
# The ClearVoice engine (PyTorch, ~1 GB) is not bundled; it stays a CLI
# option.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_paths.sh
ENGINE="${1:-$BUILD_ROOT/engine}"
CONDA="${CONDA_EXE:-$(command -v conda || echo /opt/miniconda3/bin/conda)}"

echo "==> Creating $ENGINE"
rm -rf "$ENGINE"
"$CONDA" create -y -q -p "$ENGINE" --override-channels -c conda-forge \
    "python=3.11" "numpy>=2" "libblas=*=*accelerate" pip >/dev/null

echo "==> Adding the minimal LGPL FFmpeg"
[[ -x "$BUILD_ROOT/ffmpeg/bin/ffmpeg" ]] || scripts/build-ffmpeg.sh "$BUILD_ROOT/ffmpeg"
cp "$BUILD_ROOT/ffmpeg/bin/ffmpeg" "$BUILD_ROOT/ffmpeg/bin/ffprobe" "$ENGINE/bin/"

echo "==> Installing MLX and m4bright"
"$ENGINE/bin/python" -m pip install -q --no-cache-dir "mlx>=0.20" "typer>=0.12" "rich>=13"
"$ENGINE/bin/python" -m pip install -q --no-cache-dir --no-deps .

echo "==> Checking FFmpeg capabilities"
encoders="$("$ENGINE/bin/ffmpeg" -hide_banner -encoders 2>/dev/null)"
for enc in aac wavpack; do
    grep -q " $enc " <<<"$encoders" || { echo "missing encoder: $enc"; exit 1; }
done
grep -q " aac_at " <<<"$encoders" && echo "    aac_at (AudioToolbox) available" || echo "    note: aac_at missing; using ffmpeg's aac"
"$ENGINE/bin/ffmpeg" -hide_banner -version | grep -q -- "--enable-gpl" && { echo "GPL ffmpeg found; refusing to bundle"; exit 1; }

echo "==> Trimming"
rm -rf "$ENGINE"/{include,share/doc,share/man,share/info,share/locale,conda-meta,man,ssl/man}
find "$ENGINE" -name "*.a" -delete
find "$ENGINE" -type d \( -name tests -o -name test -o -name __pycache__ -o -name idlelib -o -name tkinter -o -name turtledemo -o -name ensurepip \) -prune -exec rm -rf {} +
rm -rf "$ENGINE"/lib/python3.11/site-packages/{pip,setuptools,wheel}* "$ENGINE"/bin/{2to3*,idle3*,pydoc*,pip*}
# MLX ships C++ headers and CMake files for building extensions; not needed.
rm -rf "$ENGINE"/lib/python3.11/site-packages/mlx/{include,share} "$ENGINE"/lib/python3.11/site-packages/mlx/lib/cmake
rm -rf "$ENGINE"/lib/{tcl8*,tk8*,itcl*,libtcl*,libtk*} "$ENGINE"/lib/python3.11/lib-dynload/_tkinter*
"$ENGINE/bin/python" -m compileall -q -j 0 "$ENGINE/lib/python3.11" >/dev/null || true

echo "==> Smoke test"
"$ENGINE/bin/python" -c "import m4bright, mlx.core as mx, numpy; print('m4bright', m4bright.__version__, '| mlx', mx.__version__, '| numpy', numpy.__version__)"
du -sh "$ENGINE"
