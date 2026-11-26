#!/usr/bin/env bash
# JustKey setup: venv + dependencies + model weights + app-menu entry.
# Safe to re-run; every step skips work that is already done. Linux only.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$REPO/venv/bin/python"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_FILE="$APPS_DIR/justkey.desktop"
ICON="$REPO/justkey_gui/assets/justkey.svg"
TORCH_CMD=(pip install torch --index-url https://download.pytorch.org/whl/cu128)

SKIP_WEIGHTS=0 NO_DESKTOP=0 CHECK_ONLY=0 UNINSTALL_DESKTOP=0

usage() {
    cat <<EOF
Usage: ./setup_gui.sh [options]

Sets up the JustKey GUI for CorridorKey 2.0: creates venv/, installs PyTorch
(CUDA 12.8), requirements.txt and PySide6, downloads the model weights and adds
"JustKey" to your application menu.

Options:
  --skip-weights       don't download model weights
  --no-desktop         don't create the application-menu entry
  --uninstall-desktop  remove the application-menu entry and exit
  --check              only run the checks and a quick import test
  -h, --help           show this help
EOF
}

for arg in "$@"; do
    case "$arg" in
        --skip-weights) SKIP_WEIGHTS=1 ;;
        --no-desktop) NO_DESKTOP=1 ;;
        --uninstall-desktop) UNINSTALL_DESKTOP=1 ;;
        --check) CHECK_ONLY=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

say() { printf '==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

refresh_menu() {
    if command -v update-desktop-database >/dev/null; then
        update-desktop-database "$APPS_DIR" || true
    fi
}

if [ "$UNINSTALL_DESKTOP" = 1 ]; then
    rm -f "$DESKTOP_FILE"
    refresh_menu
    say "Removed $DESKTOP_FILE"
    exit 0
fi

[ "$(uname -s)" = Linux ] || die "JustKey setup supports Linux only."

# --- 1. Checks -------------------------------------------------------------
say "Checking system"
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/    GPU: /' || true
else
    warn "No working nvidia-smi found. Rendering needs an NVIDIA GPU with the NVIDIA driver."
fi
for tool in ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || die "$tool not found. Install it with:  sudo apt install ffmpeg"
done
command -v git >/dev/null || die "git not found (needed for a pip requirement). Install it with:  sudo apt install git"
command -v python3 >/dev/null || die "python3 not found. Install it with:  sudo apt install python3 python3-venv"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python 3.10 or newer is required (found $(python3 --version 2>&1))."
if [ ! -x "$PY" ]; then
    python3 -c 'import venv, ensurepip' 2>/dev/null \
        || die "The Python venv module is missing. Install it with:  sudo apt install python3-venv"
fi

if [ "$CHECK_ONLY" = 1 ]; then
    [ -x "$PY" ] || die "venv/ not found. Run ./setup_gui.sh first."
    say "Runtime smoke test"
    "$PY" "$REPO/scripts/smoke_test_runtime.py" --package_root "$REPO"
    say "PySide6 import"
    QT_QPA_PLATFORM=offscreen "$PY" -c "import PySide6; print('    PySide6', PySide6.__version__)"
    say "All checks passed."
    exit 0
fi

# --- 2. Python environment -------------------------------------------------
if [ ! -x "$PY" ]; then
    say "Creating venv/"
    python3 -m venv "$REPO/venv"
fi
say "Installing Python packages"
"$PY" -m pip install --upgrade pip
if ! "$PY" -c "import torch" 2>/dev/null; then
    say "Installing PyTorch: ${TORCH_CMD[*]}"
    "$PY" -m "${TORCH_CMD[@]}"
fi
"$PY" -m pip install -r "$REPO/requirements.txt"
"$PY" -m pip install "PySide6>=6.7"

# --- 3. Model weights ------------------------------------------------------
if [ "$SKIP_WEIGHTS" = 1 ]; then
    say "Skipping model weights (--skip-weights)"
else
    say "Downloading model weights (files already present are skipped)"
    "$PY" "$REPO/scripts/download_weights.py" --package_root "$REPO"
fi

# --- 4. Application-menu entry ---------------------------------------------
if [ "$NO_DESKTOP" = 1 ]; then
    say "Skipping application-menu entry (--no-desktop)"
else
    say "Writing $DESKTOP_FILE"
    mkdir -p "$APPS_DIR"
    # shortcut: Exec quoting breaks if the repo path contains " ` $ or \, move the repo if so.
    cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=JustKey
Comment=Green-screen keyer (CorridorKey 2.0)
Exec="$PY" -m justkey_gui %F
Path=$REPO
Icon=$ICON
Terminal=false
Categories=AudioVideo;Video;Graphics;
MimeType=video/quicktime;video/mp4;video/x-matroska;
StartupWMClass=JustKey
EOF
    refresh_menu
fi

cat <<EOF

JustKey is set up.
  Launch: open "JustKey" from your application menu, or run
          cd "$REPO" && venv/bin/python -m justkey_gui
  Check:  ./setup_gui.sh --check
EOF
