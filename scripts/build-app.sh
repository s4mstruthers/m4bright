#!/usr/bin/env bash
# Build m4bright.app (and optionally a signed, notarized DMG).
#
#   scripts/build-app.sh                 # build/m4bright.app, signed if a Developer ID is available
#   scripts/build-app.sh --release       # + build/m4bright-<version>.dmg, notarized and stapled
#
# Environment:
#   SIGN_IDENTITY     codesign identity (default: the first "Developer ID Application" in the keychain;
#                     "-" for ad-hoc signing)
#   NOTARY_KEYCHAIN   keychain holding that profile, if not the default one (used in CI)
#   NOTARY_PROFILE    notarytool keychain profile (default: m4bright-notary). Create it once with:
#                       xcrun notarytool store-credentials m4bright-notary --apple-id <id> --team-id <team>
#   ENGINE_DIR        prebuilt engine (default: <build root>/engine; run scripts/build-engine.sh first)
#   BUILD_ROOT        where products go (default: build/, or ~/Library/Developer/m4bright when the
#                     repo is in iCloud Drive, where code signing does not work)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
RELEASE=0
[[ "${1:-}" == "--release" ]] && RELEASE=1

VERSION="$(python3 -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"
BUILD_NUMBER="$(git rev-list --count HEAD 2>/dev/null || echo 1)"
source scripts/_paths.sh
ENGINE_DIR="${ENGINE_DIR:-$BUILD_ROOT/engine}"
OUT_DIR="${OUT_DIR:-$BUILD_ROOT}"
mkdir -p "$OUT_DIR"
APP="$OUT_DIR/m4bright.app"

echo "==> Compiling the app (release, arm64)"
swift build -c release --arch arm64 --package-path app >/dev/null
BIN="$(swift build -c release --arch arm64 --package-path app --show-bin-path)/M4Bright"

echo "==> Assembling $APP ($VERSION, build $BUILD_NUMBER)"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/m4bright"

# Icon: render, then let iconutil build every size.
ICON="$OUT_DIR/icon-1024.png"
swift scripts/make-icon.swift "$ICON" >/dev/null
ICONSET="$OUT_DIR/AppIcon.iconset"; rm -rf "$ICONSET"; mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
    sips -z $s $s "$ICON" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$ICON" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>app.m4bright</string>
    <key>CFBundleName</key><string>m4bright</string>
    <key>CFBundleDisplayName</key><string>m4bright</string>
    <key>CFBundleExecutable</key><string>m4bright</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleVersion</key><string>$BUILD_NUMBER</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSHumanReadableCopyright</key><string>MIT licensed. Models: Resemble AI (MIT), Alibaba (Apache-2.0).</string>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key><string>Audiobook</string>
            <key>CFBundleTypeRole</key><string>Viewer</string>
            <key>LSHandlerRank</key><string>Alternate</string>
            <key>LSItemContentTypes</key>
            <array>
                <string>com.apple.protected-mpeg-4-audio-b</string>
                <string>com.apple.m4a-audio</string>
                <string>public.mpeg-4-audio</string>
                <string>public.mp3</string>
                <string>org.xiph.flac</string>
                <string>com.microsoft.waveform-audio</string>
            </array>
            <key>CFBundleTypeExtensions</key>
            <array><string>m4b</string><string>m4a</string><string>mp3</string><string>flac</string><string>wav</string></array>
        </dict>
    </array>
</dict>
</plist>
PLIST

if [[ -d "$ENGINE_DIR" ]]; then
    echo "==> Embedding engine from $ENGINE_DIR"
    ditto --noextattr "$ENGINE_DIR" "$APP/Contents/Resources/engine"
    cp THIRD_PARTY_NOTICES.md LICENSE "$APP/Contents/Resources/"
else
    echo "    (no engine at $ENGINE_DIR: the app will look for a conda env named m4bright; run scripts/build-engine.sh to bundle one)"
fi

# ---- Signing -------------------------------------------------------------
# codesign rejects extended attributes ("Finder information or similar
# detritus"), which files pick up in iCloud Drive folders, Downloads, etc.
xattr -cr "$APP"
IDENTITY="${SIGN_IDENTITY:-$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)}"
IDENTITY="${IDENTITY:--}"
echo "==> Signing with: ${IDENTITY/Developer ID Application: /Developer ID: }"
SIGN=(codesign --force --timestamp --options runtime --sign "$IDENTITY")
[[ "$IDENTITY" == "-" ]] && SIGN=(codesign --force --sign -)
ENT="app/Support/m4bright.entitlements"
if [[ -d "$APP/Contents/Resources/engine" ]]; then
    # Every Mach-O inside the engine must be signed, innermost first.
    while IFS= read -r -d '' f; do
        if file -b "$f" | grep -q "Mach-O"; then
            "${SIGN[@]}" --entitlements "$ENT" "$f" >/dev/null 2>&1 || "${SIGN[@]}" --entitlements "$ENT" "$f"
        fi
    done < <(find "$APP/Contents/Resources/engine" -type f \( -name "*.so" -o -name "*.dylib" -o -perm -u+x \) -print0)
fi
"${SIGN[@]}" --entitlements "$ENT" "$APP"
codesign --verify --deep --strict "$APP" && echo "    signature OK"

if [[ $RELEASE == 1 ]]; then
    DMG="$OUT_DIR/m4bright-$VERSION.dmg"
    echo "==> Creating $DMG"
    STAGE="$OUT_DIR/dmg"; rm -rf "$STAGE" "$DMG"; mkdir -p "$STAGE"
    ditto "$APP" "$STAGE/m4bright.app"
    ln -s /Applications "$STAGE/Applications"
    hdiutil create -quiet -volname "m4bright $VERSION" -srcfolder "$STAGE" -ov -format ULFO "$DMG"
    "${SIGN[@]}" "$DMG"
    NOTARY_ARGS=(--keychain-profile "${NOTARY_PROFILE:-m4bright-notary}")
    [[ -n "${NOTARY_KEYCHAIN:-}" ]] && NOTARY_ARGS+=(--keychain "$NOTARY_KEYCHAIN")
    if [[ "$IDENTITY" == "-" ]]; then
        echo "    (ad-hoc signed: not notarizing)"
    elif ! xcrun notarytool history "${NOTARY_ARGS[@]}" >/dev/null 2>&1; then
        echo "    Notarization skipped: no notarytool credentials named '${NOTARY_PROFILE:-m4bright-notary}'."
        echo "    Store them once with:"
        echo "      xcrun notarytool store-credentials ${NOTARY_PROFILE:-m4bright-notary} --apple-id <Apple ID> --team-id <team ID>"
        echo "    The DMG is signed; Macs that download it will warn until it is notarized."
    else
        echo "==> Notarizing (this takes a few minutes)"
        xcrun notarytool submit "$DMG" "${NOTARY_ARGS[@]}" --wait
        xcrun stapler staple "$DMG"
        spctl --assess --type open --context context:primary-signature -v "$DMG"
    fi
    shasum -a 256 "$DMG" | tee "$DMG.sha256"
fi
echo "==> Done: $APP"
