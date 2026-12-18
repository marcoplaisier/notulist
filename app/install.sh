#!/usr/bin/env bash
# Builds Notulist and installs it for the current user: the binary into ~/.cargo/bin, plus an
# icon and an application-menu entry. Needs no root. Run it again after changes to update.
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
bin_dir="${CARGO_HOME:-$HOME/.cargo}/bin"
icon_dir="$data_home/icons/hicolor/scalable/apps"
menu_dir="$data_home/applications"

echo "Building and installing the notulist binary..."
# From inside app/, so rustup uses the toolchain pinned in app/rust-toolchain.toml.
(cd "$app_dir" && cargo install --locked --path . --root "$(dirname "$bin_dir")")

echo "Installing the icon and menu entry..."
install -Dm644 "$app_dir/packaging/notulist.svg" "$icon_dir/notulist.svg"
mkdir -p "$menu_dir"
# The menu does not search PATH for ~/.cargo/bin, so use the binary's full path.
sed "s|@EXEC@|$bin_dir/notulist|" "$app_dir/packaging/notulist.desktop.in" > "$menu_dir/notulist.desktop"
chmod 644 "$menu_dir/notulist.desktop"

if command -v desktop-file-validate >/dev/null; then
    desktop-file-validate "$menu_dir/notulist.desktop"
fi
if command -v update-desktop-database >/dev/null; then
    update-desktop-database -q "$menu_dir" || true
fi
if command -v gtk-update-icon-cache >/dev/null && [ -f "$data_home/icons/hicolor/index.theme" ]; then
    gtk-update-icon-cache -q -t "$data_home/icons/hicolor" || true
fi

echo "Installed: $bin_dir/notulist"
echo "Find Notulist in the applications menu (it may take a moment to appear)."
