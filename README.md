# Noci-Label (macOS)

Clinician labelling of intraoperative nociception on [VitalDB](https://vitaldb.net) TIVA cases.

This repository contains two connected tools:

1. **Screening tool** – selects eligible cases and 5-minute windows from VitalDB and writes a queue file (`queue.csv`).
2. **Noci-Label** – a desktop app in which an anaesthetist replays each window like a bedside monitor and marks sections as *likely nociception* or *unlikely / no nociception*.

The labels are intended as ground truth for training and evaluating nociception detection models.

This README is for **macOS** (Apple Silicon or Intel). All commands are run in the Terminal app.

> **Research tool only. Not validated for clinical decision-making. Do not use for patient care or drug dosing.**

---

## How it fits together

```
VitalDB cases ──► Screening ──► queue.csv ──► Noci-Label ──► labels (SQLite) ──► CSV export ──► analysis / ML
```

1. **Screen** the VitalDB cases (header-level checks, then window-finding rules) to produce `queue.csv`.
2. **Label** the queued windows in the app. Labels save as you go.
3. **Export** the labels to CSV for analysis.

---

## 1. Screening

### Case inclusion (first pass)

- All ages, sexes and BMI.
- TIVA only (no volatile agent anywhere in the case).
- General anaesthesia only (no spinal, no sedation-only).
- Thoracic and cardiac cases excluded (bypass can distort readings).
- Each case must have **ECG, arterial pressure waveform, CO2 (including EtCO2) and EEG**.
- A propofol or remifentanil TCI effect-site track must be present (either is acceptable).

### Window finding (second pass)

Each eligible case is cut into 5-minute blocks after induction and settling. Every 10 s the last 60 s mean is compared with a 15-minute local reference, and each block is assigned the highest-priority stratum it contains:

| Stratum | Meaning |
|---|---|
| `rule_positive` | MAP and HR both rise ≥ 10% with no alternative explanation (MAP < 65, pulse pressure falling, SR > 0, BIS < 40, EtCO2 change) |
| `near_miss` | HR or MAP rise alone, or both at about half the threshold |
| `detector` | Independent robust z-score ≥ 3 on HR, MAP, pulse pressure, EtCO2, BIS or EEG |
| `quiet` | None of the above |

Windows are sampled by stratum with fixed quotas. Each window records its `inclusion_prob`, so later analyses can correct for the deliberate oversampling of `rule_positive` blocks.

Cases are split into **discovery** and **locked** sets before any exclusion. Locked cases are never sampled for labelling.

> Several thresholds are marked as placeholders pending supervisor sign-off. See `LABELLING.md` for the full list.

### Running the screening tool

Requires Python 3.10–3.13 (for example from [python.org](https://www.python.org/downloads/macos/) or `brew install python@3.12`). Single-file version (no app folder needed):

```bash
python3 -m venv venv
source venv/bin/activate
pip install vitaldb pandas numpy scipy matplotlib

python noci_screen.pyz --cases cases.csv --out screen_out
```

- `cases.csv` has a `caseid` column.
- The run is **resumable**: if the connection drops it stops cleanly; re-run the same command to carry on.
- Add `--pause-s 2` to be gentler on the VitalDB server.

Outputs in `screen_out/`: `queue.csv`, `queue_meta.json`, `case_log.csv`, `frame.csv`, `flow_summary.csv`.

A notebook version (`Screening.ipynb`) runs the same steps stage by stage with graphs of included/excluded cases. Start it with `bash notebook_unix.sh`.

---

## 2. Noci-Label (the labelling app)

### Install and run

Needs a recent macOS, Python 3.10–3.13 (64-bit) and an internet connection.

1. Install Python 3.12 from [python.org](https://www.python.org/downloads/macos/), or with `brew install python@3.12`.
2. Unzip the download. macOS may block scripts downloaded from the internet. Open Terminal in the unzipped folder and run:
   ```bash
   xattr -dr com.apple.quarantine .
   chmod +x *.command *.sh
   ```
3. Double-click **`install_mac.command`**. It opens Terminal, creates a private `.venv` and installs the packages (a few minutes, once only). If macOS says it cannot verify the developer, right-click the file → **Open** → **Open**.
4. Double-click **`run_mac.command`** to start Noci-Label each time.

If the install fails, `install_log.txt` in the same folder has the details.

Running from source instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_app.py
```

### Loading a queue and resuming

1. **Open queue…** and choose `queue.csv`.
2. Enter a **Rater ID** (for example your initials).
3. Choose the role (Rater 1 = all windows, Rater 2 = second-rater subset).
4. Leave **Research mode** off for blinded labelling.
5. Press **Start**.

Labels are written immediately to `labels_<rater>.sqlite` next to the queue file. If you close and reopen the app, load the **same queue** with the **same rater ID** and it resumes at the first unlabelled window.

### Labelling a window

- Each window is 5 minutes. Waveforms (ECG, arterial, CO2, EEG) scroll on the left with numeric panels (HR, ABP/MAP/NIBP, EtCO2, SpO2, BIS/SR/SEF/MF) on the side.
- On the trend line at the base, choose a brush with **1** (*likely nociceptive*, red) or **2** (*unlikely / no nociception*, green) and **drag** to draw a section. Drag to move, drag edges to resize, right-click to remove. Several sections are allowed.
- Anything left unmarked counts as **not sure**.
- **Enter** saves and moves on. **U** undoes. **Space** plays.

### Blinding

The labeller never sees drug infusion/TCI tracks, the event log, case ID or sampling stratum (unless Research mode is switched on, in which case labels are flagged as not blinded). Numeric values only show up to the playhead.

### Exporting labels

Use **Export** in the app to write:

| File | Contents |
|---|---|
| `labels_final_<rater>.csv` | One row per window with the final label and seconds likely / unlikely / not sure |
| `revisions_<rater>.csv` | Full history of changes |
| `marked_sections_<rater>.csv` | One row per marked section (kind, start, end, duration) |
| `second_labels_<rater>.csv` | 1 Hz target: 1 likely, 0 unlikely, empty = not sure |

---

## Repository layout

```
run_app.py                  start the labelling app
install_mac.command         one-time installer (double-click)
run_mac.command             launcher (double-click)
vitaldb_explorer/
  gui/                      app screens and monitor display
  labelling/                screening, sampling, rules, label store, CLI
packaging/                  build scripts for the zips and noci_screen.pyz
Screening.ipynb             stage-by-stage screening notebook
LABELLING.md                full labelling workflow and rule details
tests/                      automated tests
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Data and privacy

- Data come from the public VitalDB dataset and are downloaded on demand and cached locally. Please follow the [VitalDB data-use terms](https://vitaldb.net) when publishing.
- Do **not** commit label files (`labels_*.sqlite`), exported CSVs, `queue.csv` or cache folders. They are listed in `.gitignore`.

## Status

Work in progress (labeller v0.4). Rule thresholds are drafts awaiting supervisor sign-off.
