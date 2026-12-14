#!/usr/bin/env bash
# Noci-Label - installer for Linux and macOS.
# Creates a private Python environment (.venv) in this folder. Does not touch your system Python. No sudo needed.
set -u
cd "$(dirname "$0")"
LOG="$PWD/install_log.txt"
OS="$(uname -s)"
echo "Install started $(date)" > "$LOG"

echo
echo "============================================================"
echo "  Noci-Label - installation ($OS)"
echo "============================================================"
echo "This takes a few minutes and needs an internet connection."
echo

fail() { local why="$1"; echo; echo "PROBLEM: $why"; shift; for l in "$@"; do echo "  $l"; done
         echo; echo "Details: $LOG"; echo "INSTALLATION DID NOT COMPLETE"; echo "FAILED: $why" >> "$LOG"; pause_exit 1; }
pause_exit() { if [ -z "${VDB_NOPAUSE:-}" ] && [ -t 0 ]; then read -r -p "Press Enter to close..." _; fi; exit "$1"; }

# ---- 1. find a supported Python (3.10 - 3.13, 64-bit)
PY=""
for cand in python3.12 python3.11 python3.13 python3.10 python3 python; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c \
     'import sys,struct; sys.exit(0 if sys.version_info[0]==3 and 10<=sys.version_info[1]<=13 and struct.calcsize("P")*8==64 else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  if [ "$OS" = "Darwin" ]; then
    fail "No supported Python (3.10-3.13, 64-bit) found." \
         "Install Python 3.12 from https://www.python.org/downloads/macos/ (or: brew install python@3.12)," \
         "then run this installer again."
  else
    fail "No supported Python (3.10-3.13, 64-bit) found." \
         "Debian/Ubuntu: sudo apt install python3 python3-venv python3-pip" \
         "Fedora: sudo dnf install python3 python3-pip      Arch: sudo pacman -S python python-pip" \
         "Then run this installer again."
  fi
fi
echo "Using: $($PY --version) ($(command -v $PY))"
echo "Using: $($PY --version)" >> "$LOG"

"$PY" -c "import venv, ensurepip" >/dev/null 2>&1 || fail "This Python lacks the venv/pip component." \
  "Debian/Ubuntu: sudo apt install python3-venv python3-pip" "Then run this installer again."

# ---- 2. private environment
if [ -x .venv/bin/python ] && ! .venv/bin/python -c "import sys" >/dev/null 2>&1; then
  echo "The existing .venv is damaged - recreating it."; rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating private environment in .venv ..."
  "$PY" -m venv .venv >> "$LOG" 2>&1 || fail "The private environment (.venv) could not be created." \
    "Make sure this folder is writable and not in a protected location."
else
  echo "Re-using existing .venv"
fi
VPY="$PWD/.venv/bin/python"

# ---- 3. packages
echo; echo "Installing required packages. Please wait ..."
"$VPY" -m pip install --upgrade pip >> "$LOG" 2>&1 || echo "pip could not be updated - continuing."
"$VPY" -m pip install --disable-pip-version-check -r requirements.txt >> "$LOG" 2>&1 || fail \
  "The required packages could not be downloaded or installed." \
  "Check your internet connection and that pypi.org / files.pythonhosted.org are not blocked." "Then run this again."

# ---- 4. self-check
echo; echo "Checking the installation ..."
if [ "$OS" = "Linux" ]; then export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"; fi
"$VPY" check_install.py >> "$LOG" 2>&1 || fail "Packages installed but the self-check failed." "See $LOG"
unset QT_QPA_PLATFORM

if [ "$OS" = "Linux" ]; then
  MISSING=""
  for lib in libxcb-cursor.so.0 libEGL.so.1 libxkbcommon-x11.so.0 libxcb-icccm.so.4 libxcb-keysyms.so.1; do
    ldconfig -p 2>/dev/null | grep -q "$lib" || MISSING="$MISSING $lib"
  done
  if [ -n "$MISSING" ]; then
    echo
    echo "NOTE: some system libraries Qt needs for a window were not found:$MISSING"
    echo "  Debian/Ubuntu: sudo apt install libxcb-cursor0 libegl1 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0"
    echo "  Fedora:        sudo dnf install xcb-util-cursor mesa-libEGL libxkbcommon-x11 xcb-util-wm xcb-util-keysyms"
    echo "  (If the app already opens, ignore this note.)"
  fi
fi

echo
echo "============================================================"
echo "  SUCCESS - installation complete."
if [ "$OS" = "Darwin" ]; then echo "  Start the app by double-clicking run_mac.command"
else echo "  Start the app with:  bash run_linux.sh"; fi
echo "============================================================"
echo "Install finished OK" >> "$LOG"
pause_exit 0
