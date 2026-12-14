# Labelling workflow (draft 0.2)

Noci-Label is the stand-alone labelling app (`run_app.py`, or `python -m vitaldb_explorer.labelling`). The researcher tools
in sections 1-2 run from the command line; section 3 is the labeller's app.

## Try it quickly (no split file)

    bash labelling_cli_unix.sh demo --cases 100 101 102 103 104 --out demo      # Windows: labelling_cli_windows.bat demo ...

Downloads those VitalDB cases (internet needed), keeps the ones that qualify (TIVA, arterial line, ECG/EEG/pleth waveforms),
and writes `demo/queue.csv` (about 12 windows). In the app: **Open queue...** -> `demo/queue.csv`, type any rater ID,
**Start**. Cases that do not qualify are listed with the reason in `demo/case_log.csv`; try other IDs if none do.
Demo queues are for trying the app only; use `screen` for the real queue.

## 1. Researcher: dry-run the sampler (no labelling)

You need three CSVs: the full case list (`caseid`), the split for EVERY case (`caseid,split` with
`discovery`/`locked`, from your existing `sha256(f"{SPLIT_SALT}-{caseid}")` code), and optionally a catalogue.

    python -m vitaldb_explorer.labelling.cli screen --cases cases.csv --split split.csv --out dryrun
    python -m vitaldb_explorer.labelling.cli screen ... --max-cases 20 --verbose     # smoke test first

Outputs in `dryrun/`: `case_log.csv` (one row per case, first failing reason), `frame.csv` (every candidate block),
`flow_summary.csv` (blocks by status and stratum, for the TRIPOD+AI flow diagram), `queue.csv`, `queue_meta.json`.
With no `locked` key in `--quotas`, locked cases are screened but never sampled.

## 2. How a window is chosen

For each case, from induction end + settling to emergence, every 10 s compare the **current mean** (last 60 s) with the
**local reference mean** (15 min, ending 2 min earlier, never reaching back before the post-induction settling period).

| Flag | Rule | Source |
|---|---|---|
| HR up / MAP up | >= +10% vs local mean | supervisor |
| Against (alternative explanation) | MAP < 65; pulse pressure falling; SR > 0; BIS < 40; EtCO2 falling or markedly up | supervisor + physiology table |
| **rule_positive** | MAP up AND HR up, no "against" flag | draft |
| **near_miss** | not rule_positive, but HR up or MAP up, or both at >= half the threshold | draft |
| **detector** | independent: 30-min robust z (median/MAD of 1-min means) >= 3 on any of HR, MAP, PP, EtCO2, BIS | draft |
| **quiet** | none of the above | draft |

Precedence rule_positive > near_miss > detector > quiet, so the strata partition the frame. 5-minute blocks are the
unit; sampling is a fixed number per stratum by hash rank (salt `w1`, not the split salt), so every window has a known
inclusion probability n/N. Defaults (300/80/60/60) put 40% of windows outside the rule.
Tags (tachycardia, bradycardia, hypotension, PP wide/narrow, BIS range, temperature, incision proximity, case context)
are stored for analysis and never shown to the rater. Every number marked PLACEHOLDER in `rules.py` / `screening.py`
needs supervisor sign-off; `rule_hash` in every row changes when any of them does.

Masks: blocks near a vasoactive bolus or vasoactive infusion step leave the frame (status `masked:...`). Opioid and
hypnotic changes are deliberately not masked.

## 3. Labeller: the Labelling page (monitor view)

Open queue -> rater ID -> Start (text too small or large: A- / A+ top right, or Ctrl+- / Ctrl++). The page replays each
5-minute window like a bedside monitor: waveforms scroll right-to-left with the newest sample at the right edge, and the
numbers for each trace sit in line beside it:

| Lane | Numbers beside it |
|---|---|
| ECG II | HR |
| ABP | systolic/diastolic, MAP |
| Pleth (optional) | SpO2 |
| CO2 (capnogram) | EtCO2 |
| EEG | BIS, SR, and SEF when the case has it |

* Lanes: choose 2-5 (default ECG, ABP, CO2, EEG). A lane the case did not record says "not recorded in this case".
* Sweep: 10 / 15 / 30 / 60 s of trace visible. Playback speed 1x-30x (default 10x, so a window takes ~30 s); the
  playhead pauses at the window end. Auto-play can be turned off.
* Trend strip (default: exactly the 5-minute window): HR / MAP / BIS. **This is where sections are marked.**
  Pick the kind with **1 Likely nociceptive** (red) or **2 Unlikely / no nociception** (green), then drag on the trend to
  place a section; add as many as you need. Drag a section to move it, drag its edges to resize, right-click to remove it,
  or click it and press 1/2 to change its kind. A new section cuts into an overlapping section of the other kind.
  **Anything left unmarked is recorded as "not sure".** Drag the cyan playhead (or click the time axis) to scrub.
* **Save & next (Enter)** stores the sections and moves on; a window with nothing marked is saved as "not sure".
* Keys: 1 / 2 section kind, Enter or N save & next, Delete removes the selected section, Space play/pause,
  Left/Right +-5 s, Up/Down speed, [ ] sweep, U undo.
* Blinding: no case ID, stratum or drug data is shown or loaded; time axes are relative ("-30 s", "now").
  Lanes and numbers use only samples at or before the playhead. The trend strip shows the whole window.
* Logged with every label: time spent, sweep, trend span, fraction of the window replayed (`viewed_frac`),
  lanes (`tracks_shown`) and numeric panels (`panels_shown`) on screen.

Labels go to `labels_<rater>.sqlite` next to the queue (append-only; undo + re-score = new revision, starting from the
earlier marks). Export writes:
* `marked_sections_<rater>.csv`: one row per section (`kind` likely/unlikely, start/end in case time and within the window).
* `second_labels_<rater>.csv`: a 1 Hz target per window: 1 = likely nociception, 0 = unlikely, **empty = not sure** (mask these).
* `labels_final_<rater>.csv`: one row per window with `noci_s`, `not_s`, `unsure_s` (seconds) and a derived window `label`
  (any likely section -> nociceptive; else any unlikely section -> not_nociceptive; nothing marked -> cannot_tell).
  The sections are the primary data: the derived window label is only a convenience.
* `revisions_<rater>.csv`: the full history.

For offline labelling build a pack on the researcher's machine and give the labeller the folder instead of internet
access: `python -m vitaldb_explorer.labelling.cli pack --queue queue.csv --out pack`.

Second rater: choose "Rater 2" and their own ID; they see only `rater2` windows (all locked windows + a shared subset),
in their own random order. Agreement: `... cli agreement --a labels_final_A.csv --b labels_final_B.csv`.

## 4. Known limits

* Rebound after a dip reads as a rise against a 15-minute mean that still contains the dip (flagged near_miss, or
  rule_positive if HR also rises). Check frequency in the dry run.
* An episode that straddles a block boundary appears in two blocks (`continues_prev`; `--drop-continuation` removes the second).
* Screening uses numeric trends only; waveform quality (EEG, ECG, pleth) is not assessed, only that the tracks exist.
* VitalDB has no pre-op HR/BP, beta-blocker status, pre-op pain or CRP/WCC/procalcitonin; `beta_blocker` defaults to False.
* Windows are clustered within cases; analyse with case-level weighting or cluster-robust intervals.

## Screening notebook (stage-by-stage funnel)

`Screening.ipynb` is the screening script as a notebook: run it top to bottom and each stage plots how many cases are in/out,
split by discovery vs locked. Open it with `bash notebook_unix.sh` (Mac/Linux) or `notebook_windows.bat` (first run installs
jupyterlab + matplotlib). Needs `cases.csv` (column `caseid`) and `split.csv` (`caseid,split`) in the app folder; set
`NOCILABEL_DEMO=1` first to try it offline on 30 synthetic cases.

* **ETCO2 requirement:** cases without an EtCO2 numeric and without the CO2 waveform (Primus/CO2) are screened out. Toggle with
  `REQUIRE_ETCO2` / `REQUIRE_CO2_WAVE` in Settings (CLI: `--no-etco2-req`, `--no-co2-wave-req`). `GENERAL_ONLY` / `--general-only`
  also drops non-general anaesthetics.
* Stage 3 is resumable (per-case cache in `screening_out/screen_cache`).
* Stage 6 is an exploratory nerve-block/regional-anaesthesia look on the final pool (event-text keywords; a lower bound).

## Single-file screening tool (no zip needed)

`noci_screen.pyz` runs the screening and writes `queue.csv` (plus `case_log.csv`, `frame.csv`, `flow_summary.csv`) with only
`pip install pandas numpy scipy vitaldb`: `python noci_screen.pyz --cases cases.csv --split split.csv --out screening_out`.
Rebuild it with `python packaging/build_screen_tool.py OUT_DIR`. First-pass criteria: general anaesthesia only, no thoracic/cardiac,
ECG + ABP + CO2 + EEG waveforms and propofol TCI; then per case no volatile agent, maintenance phase, usable HR/MAP, window finding.
