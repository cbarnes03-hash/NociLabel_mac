#!/usr/bin/env bash
# Researcher tools: ./labelling_cli_unix.sh screen|pack|agreement ...  (see LABELLING.md)
cd "$(dirname "$0")" || exit 1
exec "$PWD/.venv/bin/python" -m vitaldb_explorer.labelling.cli "$@"
