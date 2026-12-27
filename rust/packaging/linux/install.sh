#!/bin/sh
# Put Plottter in your applications menu, for you alone. install.sh --remove takes it out again.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
share=${XDG_DATA_HOME:-$HOME/.local/share}
icons=$share/icons/hicolor
if [ "${1:-}" = --remove ]; then
    rm -f "$HOME/.local/bin/plottter" "$share/applications/plottter.desktop" "$share/mime/packages/plottter.xml" \
        "$icons/scalable/apps/plottter.svg" "$icons/256x256/apps/plottter.png"
    echo "Plottter was removed. Your projects are still there."
else
    install -Dm755 "$here/plottter" "$HOME/.local/bin/plottter"
    install -Dm644 "$here/plottter.svg" "$icons/scalable/apps/plottter.svg"
    install -Dm644 "$here/plottter.png" "$icons/256x256/apps/plottter.png"
    install -Dm644 "$here/plottter-mime.xml" "$share/mime/packages/plottter.xml"
    mkdir -p "$share/applications"
    # The menu may not look in ~/.local/bin.
    sed "s|^Exec=plottter|Exec=\"$HOME/.local/bin/plottter\"|" "$here/plottter.desktop" > "$share/applications/plottter.desktop"
    echo "Plottter is in your applications menu now."
fi
if command -v update-desktop-database > /dev/null; then update-desktop-database "$share/applications" || true; fi
if command -v update-mime-database > /dev/null; then update-mime-database "$share/mime" || true; fi
