#!/bin/sh
# Make a disk image from a built program: build-dmg.sh PROGRAM LICENCES.txt OUTPUT.dmg
set -eu
rust=$(cd "$(dirname "$0")/../.." && pwd)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$rust/Cargo.toml" | head -1)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
app=$work/disk/Plottter.app/Contents
mkdir -p "$app/MacOS" "$app/Resources/licences" "$work/icon.iconset"
cp "$1" "$app/MacOS/plottter"
cp "$2" "$rust/LICENSE" "$rust"/assets/fonts/OFL*.txt "$rust/assets/fonts/SOURCES.md" "$app/Resources/licences/"
for n in 16 32 128 256; do cp "$rust/assets/icon/$n.png" "$work/icon.iconset/icon_${n}x$n.png"; done
cp "$rust/assets/icon/32.png" "$work/icon.iconset/icon_16x16@2x.png"
cp "$rust/assets/icon/64.png" "$work/icon.iconset/icon_32x32@2x.png"
cp "$rust/assets/icon/256.png" "$work/icon.iconset/icon_128x128@2x.png"
iconutil -c icns "$work/icon.iconset" -o "$app/Resources/plottter.icns"
cat > "$app/Info.plist" <<END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Plottter</string>
  <key>CFBundleIdentifier</key><string>io.github.bassam22222.plottter</string>
  <key>CFBundleExecutable</key><string>plottter</string>
  <key>CFBundleIconFile</key><string>plottter</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
END
# Not a certificate, but without any signature Macs with Apple chips refuse to start a program.
codesign --force --sign - "$work/disk/Plottter.app"
ln -s /Applications "$work/disk/Applications"
hdiutil create -quiet -volname Plottter -srcfolder "$work/disk" -format UDZO "$3"
