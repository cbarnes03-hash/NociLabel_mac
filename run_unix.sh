#!/usr/bin/env bash
# Starts the application with the private .venv environment.
cd "$(dirname "$0")" || exit 1
VPY="$PWD/.venv/bin/python"
if [ ! -x "$VPY" ]; then
  echo "The application has not been installed yet. Run the installer first ($( [ "$(uname -s)" = Darwin ] && echo install_mac.command || echo "bash install_linux.sh" ))."
  [ -t 0 ] && read -r -p "Press Enter to close..." _; exit 1
fi
if ! "$VPY" check_install.py --quiet >/dev/null 2>&1; then
  echo "Some components are missing or damaged. Re-run the installer (safe to repeat). Details:"
  "$VPY" check_install.py
  [ -t 0 ] && read -r -p "Press Enter to close..." _; exit 1
fi
# Linux: Qt's Wayland plugin is unreliable (e.g. ChromeOS "penguin" container: "The Wayland connection broke").
# Use X11/XWayland (xcb) when a DISPLAY exists. Override with QT_QPA_PLATFORM=wayland if you really want Wayland.
if [ "$(uname -s)" = "Linux" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
  if [ -n "${DISPLAY:-}" ]; then export QT_QPA_PLATFORM=xcb
  else echo "Note: DISPLAY is not set; if no window opens run:  export DISPLAY=:0  and try again."; fi
fi
if [ -n "${VDB_DRYRUN:-}" ]; then echo "DRYRUN would launch: $VPY run_app.py"; exit 0; fi
exec "$VPY" run_app.py "$@"
