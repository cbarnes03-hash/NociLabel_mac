#!/usr/bin/env bash
# Opens the screening notebook (Screening.ipynb) in your browser using the private .venv.
# First run installs matplotlib + jupyterlab (a few minutes). Set NOCILABEL_DEMO=1 for the offline demo.
cd "$(dirname "$0")" || exit 1
VPY="$PWD/.venv/bin/python"
[ -x "$VPY" ] || { echo "Run the installer first."; exit 1; }
"$VPY" -c "import jupyterlab, matplotlib" 2>/dev/null || "$VPY" -m pip install -r requirements-notebook.txt || exit 1
exec "$VPY" -m jupyterlab Screening.ipynb
