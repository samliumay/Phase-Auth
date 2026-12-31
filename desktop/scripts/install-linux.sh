#!/usr/bin/env bash
# Installs the Phase-Auth desktop AppImage for the current user (no root required):
#   ~/Applications/Phase-Auth-<version>-x86_64.AppImage
#   ~/.local/bin/phase-auth-desktop
#   ~/.local/share/applications/phase-auth-desktop.desktop
#   ~/.local/share/icons/hicolor/128x128/apps/phase-auth-desktop.png
#
# Usage:
#   desktop/scripts/install-linux.sh path/to/Phase-Auth_0.1.0_amd64.AppImage [SHA256SUMS.txt]
#   desktop/scripts/install-linux.sh --uninstall
set -euo pipefail

APPS="$HOME/Applications"
BIN_DIR="$HOME/.local/bin"
BIN="$BIN_DIR/phase-auth-desktop"
DESKTOP="$HOME/.local/share/applications/phase-auth-desktop.desktop"
ICON="$HOME/.local/share/icons/hicolor/128x128/apps/phase-auth-desktop.png"
MARKER="# Installed by desktop/scripts/install-linux.sh (Phase-Auth)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

is_ours() { [[ -f "$1" && ! -L "$1" ]] && grep -qxF -- "$MARKER" "$1"; }

if [[ "${1:-}" == "--uninstall" ]]; then
  if is_ours "$BIN"; then rm -f -- "$BIN"; else [[ -e "$BIN" ]] && echo "Left $BIN alone: not ours."; fi
  if is_ours "$DESKTOP"; then rm -f -- "$DESKTOP"; fi
  rm -f -- "$ICON" "$APPS"/Phase-Auth-*-x86_64.AppImage
  command -v update-desktop-database >/dev/null && update-desktop-database "$(dirname -- "$DESKTOP")" >/dev/null 2>&1 || true
  echo "Removed Phase-Auth desktop app, launcher, and menu entry."
  exit 0
fi

src="${1:?usage: install-linux.sh <AppImage> [SHA256SUMS.txt] | --uninstall}"
sums="${2:-}"
[[ -f "$src" ]] || { echo "No such file: $src" >&2; exit 1; }

if [[ -n "$sums" ]]; then
  want="$(grep -F -- "$(basename -- "$src")" "$sums" | awk '{print $1}' | head -1)"
  have="$(sha256sum -- "$src" | awk '{print $1}')"
  [[ -n "$want" && "$want" == "$have" ]] || { echo "Checksum does not match $sums: not installing." >&2; exit 1; }
  echo "Checksum OK."
fi

for f in "$BIN" "$DESKTOP"; do
  if [[ -e "$f" || -L "$f" ]] && ! is_ours "$f"; then
    echo "$f exists and was not written by this script: not installing." >&2
    exit 1
  fi
done

version="$(basename -- "$src" | sed -nE 's/.*_([0-9]+\.[0-9]+\.[0-9]+)_.*/\1/p')"
[[ -n "$version" ]] || version="0.1.0"
mkdir -p -- "$APPS" "$BIN_DIR" "$(dirname -- "$DESKTOP")" "$(dirname -- "$ICON")"
dest="$APPS/Phase-Auth-$version-x86_64.AppImage"
install -m 0755 -- "$src" "$dest"

cat > "$BIN" <<LAUNCHER
#!/usr/bin/env bash
$MARKER
set -euo pipefail
APP="\$(command ls -1 "\$HOME"/Applications/Phase-Auth-*-x86_64.AppImage 2>/dev/null | sort -V | tail -1)"
[[ -n "\$APP" && -x "\$APP" ]] || { echo "No Phase-Auth-*-x86_64.AppImage in ~/Applications" >&2; exit 1; }
exec setsid -f "\$APP" "\$@" >/dev/null 2>&1 < /dev/null
LAUNCHER
chmod 0755 "$BIN"

if [[ -f "$HERE/../src-tauri/icons/128x128.png" ]]; then
  install -m 0644 -- "$HERE/../src-tauri/icons/128x128.png" "$ICON"
fi

cat > "$DESKTOP" <<ENTRY
[Desktop Entry]
$MARKER
Type=Application
Name=Phase-Auth
Comment=Continuous mutual voice-call authentication workbench
Exec=$BIN
Icon=phase-auth-desktop
Terminal=false
Categories=AudioVideo;Security;Utility;
StartupWMClass=phase-auth-desktop
ENTRY
command -v update-desktop-database >/dev/null && update-desktop-database "$(dirname -- "$DESKTOP")" >/dev/null 2>&1 || true

echo "Installed Phase-Auth $version:"
echo "  $dest"
echo "  command: $BIN"
echo "  menu entry: $DESKTOP"
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) echo "Note: $BIN_DIR is not on your PATH; add it to run phase-auth-desktop from a terminal." ;; esac
