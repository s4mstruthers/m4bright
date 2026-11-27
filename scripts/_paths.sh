# Where build products go. Inside iCloud Drive, files pick up metadata that
# breaks code signing, and paths baked into the engine would point into a
# protected folder, so build elsewhere when the repo lives there.
ROOT="$(pwd)"
if [[ "$ROOT" == *"/Mobile Documents/"* ]]; then
    BUILD_ROOT="${BUILD_ROOT:-$HOME/Library/Developer/m4bright}"
else
    BUILD_ROOT="${BUILD_ROOT:-$ROOT/build}"
fi
mkdir -p "$BUILD_ROOT"
