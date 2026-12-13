#!/bin/bash
# Builds the Mac app: app/native/build/Lapwalker.app.
#
#   bash app/native/build_app.sh
#
# Open it from there, or copy it to /Applications. The app remembers where this project is (LapwalkerRoot in
# its Info.plist), so build it again after moving the project. Needs Xcode or the Command Line Tools.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/build/Lapwalker.app"
WORK="$HERE/build/work"
rm -rf "$OUT" "$WORK"
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources" "$WORK"

xcrun swiftc -O -target arm64-apple-macos13.3 -framework AppKit -framework WebKit \
  "$HERE/Lapwalker.swift" -o "$OUT/Contents/MacOS/Lapwalker"

# the icon in every size macOS asks for
xcrun swiftc -O "$HERE/make_icon.swift" -o "$WORK/make_icon"
"$WORK/make_icon" "$WORK/icon_1024.png"
ICONSET="$WORK/AppIcon.iconset"
mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$WORK/icon_1024.png" --out "$ICONSET/icon_${s}x${s}.png" > /dev/null
  sips -z $((2 * s)) $((2 * s)) "$WORK/icon_1024.png" --out "$ICONSET/icon_${s}x${s}@2x.png" > /dev/null
done
iconutil -c icns "$ICONSET" -o "$OUT/Contents/Resources/AppIcon.icns"

# Info.plist values are XML text: the project path is escaped for it
ROOT_XML="$(printf '%s' "$ROOT" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')"
cat > "$OUT/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Lapwalker</string>
  <key>CFBundleDisplayName</key><string>Lapwalker</string>
  <key>CFBundleIdentifier</key><string>local.lapwalker.app</string>
  <key>CFBundleExecutable</key><string>Lapwalker</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>13.3</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>LapwalkerRoot</key><string>$ROOT_XML</string>
</dict>
</plist>
EOF
codesign --force --sign - "$OUT" > /dev/null
rm -rf "$WORK"
echo "built $OUT"
