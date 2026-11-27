#!/usr/bin/env bash
# Build a small, LGPL-only, audio-focused FFmpeg for the m4bright app bundle.
#
#   scripts/build-ffmpeg.sh [prefix]          # default prefix: build/ffmpeg
#
# Only what m4bright uses is enabled: audio decoders/encoders (including
# Apple's AudioToolbox AAC), the MP4/M4B, MP3, FLAC, WAV and WavPack
# containers, FFMETADATA, cover-image copying, and the filters the pipeline
# runs (resampling, downmix, trim/pad, EBU R128 loudness, EQ). No GPL or
# non-free code, no network, no external libraries; binaries are static.
# The source tarball is pinned by SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_paths.sh
VERSION=9.0.2
SHA256="${FFMPEG_SHA256:-}"
PREFIX="${1:-$BUILD_ROOT/ffmpeg}"
SRC="$BUILD_ROOT/ffmpeg-src/ffmpeg-$VERSION"

mkdir -p "$BUILD_ROOT/ffmpeg-src"
TARBALL="$BUILD_ROOT/ffmpeg-src/ffmpeg-$VERSION.tar.xz"
if [[ ! -f "$TARBALL" ]]; then
    echo "==> Downloading FFmpeg $VERSION source from ffmpeg.org"
    curl -fsSL -o "$TARBALL" "https://ffmpeg.org/releases/ffmpeg-$VERSION.tar.xz"
fi
actual="$(shasum -a 256 "$TARBALL" | cut -d' ' -f1)"
if [[ -n "$SHA256" && "$actual" != "$SHA256" ]]; then
    echo "SHA-256 mismatch for $TARBALL: $actual"; exit 1
fi
echo "    sha256 $actual"
rm -rf "$SRC" && tar -xf "$TARBALL" -C "$BUILD_ROOT/ffmpeg-src"

DECODERS="aac,aac_latm,aac_at,mp3float,mp3,mp2float,flac,alac,wavpack,opus,vorbis,ac3,eac3,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s32le,pcm_f32le,pcm_f64le,pcm_u8,mjpeg,png,wrapped_avframe"
ENCODERS="aac,aac_at,alac,flac,wavpack,pcm_s16le,pcm_s24le,pcm_f32le,png,mjpeg"
DEMUXERS="mov,mp3,flac,wav,aac,ogg,wv,matroska,ffmetadata,image2,image_png_pipe,image_jpeg_pipe,pcm_f32le,pcm_s16le"
MUXERS="mp4,ipod,mov,flac,wav,wv,ffmetadata,image2,null,pcm_f32le,pcm_s16le,adts"
FILTERS="anullsrc,aevalsrc,sine,color,alimiter,asetpts,aresample,aformat,anull,pan,atrim,apad,adelay,loudnorm,ebur128,astats,volumedetect,treble,bass,lowpass,highpass,equalizer,volume,null,copy,format,scale"
PARSERS="aac,aac_latm,mpegaudio,flac,opus,vorbis,ac3,mjpeg,png,wrapped_avframe"

echo "==> Configuring (LGPL, static, audio only)"
cd "$SRC"
./configure --prefix="$PREFIX" \
    --disable-gpl --disable-nonfree --disable-network --disable-autodetect \
    --enable-audiotoolbox --enable-zlib --enable-swresample --enable-swscale \
    --disable-everything --disable-doc --disable-debug --disable-ffplay \
    --enable-ffmpeg --enable-ffprobe --enable-static --disable-shared \
    --enable-protocol=file,pipe \
    --enable-decoder="$DECODERS" --enable-encoder="$ENCODERS" \
    --enable-demuxer="$DEMUXERS" --enable-muxer="$MUXERS" \
    --enable-filter="$FILTERS" --enable-parser="$PARSERS" \
    --enable-bsf=aac_adtstoasc --enable-indev=lavfi \
    --arch=arm64 --cc=clang --extra-cflags="-mmacosx-version-min=15.0" \
    --extra-ldflags="-mmacosx-version-min=15.0" >/dev/null

echo "==> Building"
make -j"$(sysctl -n hw.ncpu)" >/dev/null
make install >/dev/null
echo "==> Installed to $PREFIX/bin"
"$PREFIX/bin/ffmpeg" -hide_banner -version | head -1
ls -lh "$PREFIX/bin"
