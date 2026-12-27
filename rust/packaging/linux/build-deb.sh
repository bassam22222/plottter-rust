#!/bin/sh
# Make a .deb from a built program: build-deb.sh PROGRAM LICENCES.txt OUTPUT_FOLDER
set -eu
here=$(cd "$(dirname "$0")" && pwd)
rust=$here/../..
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$rust/Cargo.toml" | head -1)
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
share=$root/usr/share
install -Dm755 "$1" "$root/usr/bin/plottter"
install -Dm644 "$here/plottter.desktop" "$share/applications/plottter.desktop"
install -Dm644 "$here/plottter-mime.xml" "$share/mime/packages/plottter.xml"
install -Dm644 "$rust/assets/icon/plottter.svg" "$share/icons/hicolor/scalable/apps/plottter.svg"
for n in 16 24 32 48 64 128 256; do
    install -Dm644 "$rust/assets/icon/$n.png" "$share/icons/hicolor/${n}x$n/apps/plottter.png"
done
doc=$share/doc/plottter
install -Dm644 "$rust/LICENSE" "$doc/copyright"
install -Dm644 "$2" "$doc/THIRD-PARTY-LICENSES.txt"
for f in OFL.txt OFL-inkscapestrokefont.txt SOURCES.md; do
    install -Dm644 "$rust/assets/fonts/$f" "$doc/fonts/$f"
done
mkdir "$root/DEBIAN"
cat > "$root/DEBIAN/control" <<END
Package: plottter
Version: $version
Architecture: amd64
Section: graphics
Priority: optional
Maintainer: bassam22222 <53134271+bassam22222@users.noreply.github.com>
Homepage: https://github.com/bassam22222/plottter-rust
Installed-Size: $(du -sk "$root/usr" | cut -f1)
Depends: libc6 (>= 2.35), libgcc-s1, libgl1, libegl1, libx11-6, libx11-xcb1, libxcursor1, libxi6, libxkbcommon0, libxkbcommon-x11-0
Recommends: curl, xdg-desktop-portal
Suggests: ffmpeg
Description: Vector art for pen plotters
 Draws patterns, pictures, text, sound, maps and 3D models as lines for pen
 plotters, and writes SVG, HPGL, G-code and Mural files.
END
chmod -R u=rwX,go=rX "$root"
dpkg-deb --root-owner-group --build "$root" "$3/plottter_${version}_amd64.deb"
