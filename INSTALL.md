# Install on macOS

Needs: a recent macOS (Apple Silicon or Intel), Python 3.10-3.13 (64-bit), an internet connection.

1. Install Python 3.12 from https://www.python.org/downloads/macos/ (or `brew install python@3.12`).
2. Unzip. macOS may block scripts downloaded from the internet: open Terminal in the folder and run
   `xattr -dr com.apple.quarantine .` then `chmod +x *.command *.sh`.
3. Double-click **install_mac.command** (opens Terminal, creates a private `.venv`, installs packages; takes a few minutes).
   If macOS says it cannot verify the developer, right-click the file -> Open -> Open.
4. Double-click **run_mac.command** -> opens Noci-Label.

Researcher tools (screen, pack, agreement), from Terminal in this folder:
`bash labelling_cli_unix.sh screen --cases cases.csv --split split.csv --out dryrun` (see LABELLING.md).

If it fails: `install_log.txt` has the details.

Screening notebook: see LABELLING.md (`notebook_unix.sh`).
