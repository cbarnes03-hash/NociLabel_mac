"""Labelling: the clinician rates queued windows as nociceptive / not nociceptive / cannot tell.

The page behaves like a bedside monitor: waveforms scroll right-to-left with the newest sample at the right edge, a
numeric panels beside each waveform (HR by the ECG, ABP/MAP by the arterial trace, EtCO2 by the capnogram, SpO2 by
the pleth, BIS/SR/SEF by the EEG) show the values at the playhead, and the playhead replays the 5-minute block at an
adjustable speed (scrub with the trend strip or the arrow keys).

Design rules (see labelling/sources.py for enforcement):
* Blinded: no case ID, no stratum, no drug or event tracks (unless research mode, which is flagged in every label).
  Time axes are relative ("-30 s", "now"), never clock time or time since induction.
* Causal: lanes and numbers only ever use samples at or before the playhead, and nothing after the window end is loaded.
* Undo goes back to the previous window; re-scoring adds a revision (nothing is overwritten).
* Order is random and rater-specific; the rater resumes where they stopped.
* What was on screen is recorded with each label (sweep, trend span, numeric panels shown, fraction of block replayed).
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from ..data_access import KIND_NUMERIC
from ..labelling import sources as SRC
from ..labelling import store as ST
from . import common
from . import monitor as M
from .workers import run_task

SWEEPS = [10, 15, 30, 60]
SPEEDS = [1, 2, 5, 10, 30]
DEFAULT_SWEEP, DEFAULT_SPEED, DEFAULT_TREND_S = 30, 10, 300.0       # trend = the 5-minute window being labelled
MIN_TRACKS, MAX_TRACKS, MAX_TRACKS_RESEARCH = 2, 5, 7
LANE_LEAD_S = 60.0                      # waveform context fetched before the block start (>= longest sweep)
NUMERIC_LEAD_S = 1800.0
NUMERIC_MAX_AGE_S = 10.0
NIBP_MAX_AGE_S = 900.0        # a cuff reading stays on screen until the next one (or 15 min)
LABEL_TEXT = {"nociceptive": "likely nociception", "not_nociceptive": "unlikely nociception", "cannot_tell": "nothing marked (not sure)"}
LABEL_COL = {"nociceptive": M.RED, "not_nociceptive": M.GREEN, "cannot_tell": M.AMBER}

def build_style() -> str:
    """Page style sheet; every font size goes through monitor.px so the A- / A+ text-size control scales it."""
    px = M.px
    return f"""
QWidget#labelpage {{ background:{M.BG0}; color:{M.TEXT}; font-family:{M.UI_CSS}; font-size:{px(15)}px; }}
QWidget#labelpage QLabel {{ background:transparent; color:{M.TEXT}; font-size:{px(15)}px; }}
QFrame#bar, QFrame#setup {{ background:{M.BG1}; border:1px solid {M.LINE}; border-radius:10px; }}
QFrame#tile {{ background:{M.BG1}; border:1px solid {M.LINE}; border-radius:12px; }}
QLabel#brand {{ font-size:{px(17)}px; font-weight:700; letter-spacing:3px; color:{M.CYAN}; }}
QLabel#muted {{ color:{M.MUTED}; font-size:{px(13)}px; font-weight:600; letter-spacing:1px; }}
QLabel#hint {{ color:{M.MUTED}; font-size:{px(14)}px; }}
QLabel#counter {{ font-family:{M.MONO_CSS}; font-size:{px(17)}px; font-weight:700; }}
QLabel#clock {{ font-family:{M.MONO_CSS}; font-size:{px(15)}px; font-weight:700; color:{M.TEXT}; }}
QPushButton, QToolButton {{ background:{M.BG2}; color:{M.TEXT}; border:1px solid {M.LINE}; border-radius:8px;
    padding:{px(5)}px {px(12)}px; font-size:{px(15)}px; }}
QPushButton:hover, QToolButton:hover {{ border-color:{M.CYAN}; }}
QPushButton:disabled, QToolButton:disabled {{ color:{M.DIM}; background:{M.BG1}; }}
QPushButton:checked {{ background:#0E3447; border-color:{M.CYAN}; color:{M.CYAN}; font-weight:700; }}
QPushButton#start {{ background:{M.CYAN}; color:#021018; font-weight:700; border:none; }}
QPushButton#play {{ background:{M.CYAN}; color:#021018; font-weight:700; border:none; min-width:{px(110)}px; }}
QPushButton#size {{ padding:{px(4)}px {px(10)}px; font-weight:700; }}
QPushButton[label="true"] {{ font-size:{px(18)}px; font-weight:700; border-width:2px; border-radius:12px; }}
QLineEdit, QComboBox {{ background:{M.BG0}; color:{M.TEXT}; border:1px solid {M.LINE}; border-radius:7px;
    padding:{px(5)}px {px(10)}px; font-size:{px(15)}px; }}
QComboBox QAbstractItemView {{ background:{M.BG1}; color:{M.TEXT}; selection-background-color:#0E3447;
    font-size:{px(15)}px; }}
QCheckBox {{ color:{M.TEXT}; font-size:{px(14)}px; spacing:8px; }}
QCheckBox::indicator {{ width:{px(18)}px; height:{px(18)}px; border:2px solid {M.MUTED}; border-radius:5px; background:{M.BG0}; }}
QCheckBox::indicator:checked {{ background:{M.CYAN}; border-color:{M.CYAN}; }}
QProgressBar {{ background:{M.BG2}; border:none; border-radius:3px; max-height:6px; }}
QProgressBar::chunk {{ background:{M.CYAN}; border-radius:3px; }}
QMenu {{ background:{M.BG1}; color:{M.TEXT}; border:1px solid {M.LINE}; font-size:{px(15)}px; }}
QMenu::item {{ padding:{px(6)}px {px(18)}px; }}
QMenu::item:selected {{ background:#0E3447; }}
QToolTip {{ background:{M.BG2}; color:{M.TEXT}; border:1px solid {M.CYAN}; }}
"""


class LabelPage(QWidget):
    scale_changed = Signal(float)

    def __init__(self, session=None, source_factory: Optional[Callable[[bool], object]] = None):
        super().__init__()
        self.setObjectName("labelpage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.session = session
        self._source_factory = source_factory or (lambda research: SRC.LiveSource(research_mode=research, keep=4))
        self.queue: Optional[pd.DataFrame] = None
        self.queue_path: Optional[Path] = None
        self.order: list[str] = []
        self.pos = -1
        self.store: Optional[ST.LabelStore] = None
        self.source = None
        self.research = False
        self.available: dict[str, str] = {}
        self.data: dict[str, SRC.TrackData] = {}          # logical -> data (lanes and numerics)
        self._token = 0
        self._ready = False
        self._finished = False
        self._shown_at = 0.0
        self._prefetched: set = set()
        self.sweep_s = float(DEFAULT_SWEEP)
        self.speed = float(DEFAULT_SPEED)
        self.trend_span_s = DEFAULT_TREND_S
        self.spans: list = []                      # marked sections [(start_s, end_s, kind)] in case time; unmarked = not sure
        self.brush = "nociceptive"
        self.t_play = 0.0
        self.max_play = 0.0
        self.block = (0.0, 0.0)
        self.playing = False
        self._last_tick = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(6)

        # ---- top bar
        bar = QFrame()
        bar.setObjectName("bar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 4, 14, 4)
        brand = QLabel("NOCI·LABEL")
        brand.setObjectName("brand")
        self.led = QLabel("●")
        self.led.setStyleSheet(f"color:{M.DIM}; font-size:16px; background:transparent;")
        self.state_lbl = QLabel("No queue")
        self.counter = QLabel("")
        self.counter.setObjectName("counter")
        self.cur_lbl = QLabel("")
        self.cur_lbl.setObjectName("muted")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(180)
        self.size_dn, self.size_up = QPushButton("A−"), QPushButton("A+")
        for b_, tip, d in ((self.size_dn, "Smaller text (Ctrl+-)", -1), (self.size_up, "Larger text (Ctrl++)", 1)):
            b_.setObjectName("size")
            b_.setToolTip(tip)
            b_.clicked.connect(lambda _=False, dd=d: self.step_scale(dd))
        self.setup_btn = QPushButton("Session")
        self.setup_btn.setCheckable(True)
        self.setup_btn.setChecked(True)
        self.setup_btn.toggled.connect(lambda on: self.setup_frame.setVisible(on))
        for w in (brand, self.led, self.state_lbl):
            bl.addWidget(w)
        bl.addSpacing(14)
        self.status = QLabel("Open a queue, enter your rater ID, press Start")
        self.status.setObjectName("hint")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status.setMinimumWidth(100)
        bl.addWidget(self.status, 1)
        for w in (self.cur_lbl, self.counter, self.progress, self.size_dn, self.size_up, self.setup_btn):
            bl.addWidget(w)
        bl.setSpacing(12)
        root.addWidget(bar)

        # ---- setup row (collapsible)
        self.setup_frame = QFrame()
        self.setup_frame.setObjectName("setup")
        sl = QHBoxLayout(self.setup_frame)
        sl.setContentsMargins(12, 8, 12, 8)
        self.open_btn = QPushButton("Open queue…")
        self.open_btn.clicked.connect(self._choose_queue)
        self.pack_btn = QPushButton("Offline pack…")
        self.pack_btn.setToolTip("Optional: a folder built by the researcher so no internet access is needed.")
        self.pack_btn.clicked.connect(self._choose_pack)
        self.rater_edit = QLineEdit()
        self.rater_edit.setPlaceholderText("Rater ID")
        self.rater_edit.setFixedWidth(120)
        self.role_box = QComboBox()
        self.role_box.addItem("Rater 1 (all windows)", 1)
        self.role_box.addItem("Rater 2 (second-rater windows)", 2)
        self.research_chk = QCheckBox("Research mode (show drug)")
        self.research_chk.setToolTip("Not for labelling: shows drug traces. Every label made in this mode is flagged.")
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("start")
        self.start_btn.clicked.connect(self.start)
        for w in (self.open_btn, self.pack_btn, self.rater_edit, self.role_box, self.research_chk, self.start_btn):
            sl.addWidget(w)
        sl.addStretch(1)
        root.addWidget(self.setup_frame)

        # ---- display controls
        ctl = QHBoxLayout()
        cap = QLabel("TRACKS")
        cap.setObjectName("muted")
        ctl.addWidget(cap)
        self.track_boxes: dict[str, QPushButton] = {}
        self.track_row = QHBoxLayout()
        self.track_row.setSpacing(6)
        ctl.addLayout(self.track_row)
        ctl.addSpacing(14)
        ctl.addWidget(self._muted("SWEEP"))
        self.sweep_box = QComboBox()
        for s in SWEEPS:
            self.sweep_box.addItem(f"{s} s", s)
        self.sweep_box.setCurrentIndex(SWEEPS.index(DEFAULT_SWEEP))
        self.sweep_box.currentIndexChanged.connect(self._sweep_changed)
        ctl.addWidget(self.sweep_box)
        ctl.addSpacing(8)
        ctl.addWidget(self._muted("TREND"))
        self.trend_box = QComboBox()
        for m in (5, 10, 15, 30):
            self.trend_box.addItem(f"{m} min", m)
        self.trend_box.setCurrentIndex(0)
        self.trend_box.currentIndexChanged.connect(self._trend_changed)
        ctl.addWidget(self.trend_box)
        ctl.addStretch(1)
        root.addLayout(ctl)

        # ---- monitor canvas + trend strip
        self.canvas = M.MonitorCanvas()
        root.addWidget(self.canvas, 1)
        self.trend = M.TrendStrip()
        self.trend.scrubbed.connect(self.scrub)
        self.trend.spans_changed.connect(self._spans_changed)
        root.addWidget(self.trend)

        # ---- transport
        tr = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setObjectName("play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.restart_btn = QPushButton("⏮")
        self.restart_btn.setToolTip("Back to the start of the window")
        self.restart_btn.clicked.connect(lambda: self.scrub(self.block[0]))
        self.speed_box = QComboBox()
        for s in SPEEDS:
            self.speed_box.addItem(f"{s}×", s)
        self.speed_box.setCurrentIndex(SPEEDS.index(DEFAULT_SPEED))
        self.speed_box.currentIndexChanged.connect(self._speed_changed)
        self.autoplay = QCheckBox("Auto-play each window")
        self.autoplay.setChecked(True)
        self.clock = QLabel("")
        self.clock.setObjectName("clock")
        self.marks_lbl = QLabel("")
        self.marks_lbl.setObjectName("hint")
        self.clear_marks_btn = QPushButton("Clear marks")
        self.clear_marks_btn.setToolTip("Remove every marked section from this window.")
        self.clear_marks_btn.clicked.connect(self.trend.clear_spans)
        for w in (self.play_btn, self.restart_btn, self._muted("SPEED"), self.speed_box, self.autoplay):
            tr.addWidget(w)
        tr.addStretch(1)
        tr.addWidget(self.marks_lbl)
        tr.addWidget(self.clear_marks_btn)
        tr.addSpacing(12)
        tr.addWidget(self.clock)
        root.addLayout(tr)

        # ---- label buttons
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn = {}
        cap = QLabel("MARK AS")
        cap.setObjectName("muted")
        row.addWidget(cap)
        for key, text in (("nociceptive", "1   Likely nociceptive"), ("not_nociceptive", "2   Unlikely / no nociception")):
            b = QPushButton(text)
            b.setProperty("label", "true")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setStyleSheet(f"QPushButton{{color:{LABEL_COL[key]};border-color:{LABEL_COL[key]};}}"
                            f"QPushButton:hover{{background:{LABEL_COL[key]};color:#021018;}}"
                            f"QPushButton:checked{{background:{LABEL_COL[key]};color:#021018;}}"
                            f"QPushButton:disabled{{color:{M.DIM};border-color:{M.LINE};}}")
            b.clicked.connect(lambda _=False, k=key: self.set_brush(k))
            self.btn[key] = b
            row.addWidget(b, 3)
        self.btn["nociceptive"].setChecked(True)
        self.btn["nociceptive"].setToolTip("Choose, then drag on the trend line to mark a section as likely nociception. "
                                           "If a section is selected it changes to this kind.")
        self.btn["not_nociceptive"].setToolTip("Choose, then drag on the trend line to mark a section as unlikely / no "
                                               "nociception. Anything you leave unmarked counts as not sure.")
        self.undo_btn = QPushButton("Undo  (U)")
        self.undo_btn.setToolTip("Go back to the previous window to re-score it. The earlier label is kept in the history.")
        self.undo_btn.clicked.connect(self.undo)
        self.next_btn = QPushButton("Save && next  (Enter)")
        self.next_btn.setObjectName("start")
        self.next_btn.setToolTip("Save the marked sections for this window and move on. Anything unmarked is recorded as "
                                 "not sure, so an unmarked window is saved as 'not sure'.")
        self.next_btn.clicked.connect(self.next)
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self.export)
        row.addSpacing(10)
        for w in (self.undo_btn, self.next_btn, self.export_btn):
            row.addWidget(w, 1)
        root.addLayout(row)

        self._load_anim = QTimer(self)                      # repaints the indeterminate loading bar
        self._load_anim.setInterval(40)
        self._load_anim.timeout.connect(self.canvas.update)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        for keys, fn in ((("1",), lambda: self.set_brush("nociceptive")), (("2",), lambda: self.set_brush("not_nociceptive")),
                         (("U", "Backspace"), self.undo), (("N", "Return", "Enter"), self.next), (("Space",), self.toggle_play), (("Delete",), self.trend.delete_selected),
                         (("Left",), lambda: self.advance(-5.0)), (("Right",), lambda: self.advance(5.0)),
                         (("Up",), lambda: self._step_speed(1)), (("Down",), lambda: self._step_speed(-1)),
                         (("[",), lambda: self._step_sweep(-1)), (("]",), lambda: self._step_sweep(1))):
            for k in keys:
                sc = QShortcut(QKeySequence(k), self)
                sc.setContext(Qt.WidgetWithChildrenShortcut)
                sc.activated.connect(fn)
        for k in ("Ctrl+=", "Ctrl++"):
            sc = QShortcut(QKeySequence(k), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda: self.step_scale(1))
        sc = QShortcut(QKeySequence("Ctrl+-"), self)
        sc.setContext(Qt.WidgetWithChildrenShortcut)
        sc.activated.connect(lambda: self.step_scale(-1))
        self._build_track_boxes()
        self._set_enabled(False)
        self._show_idle("No queue loaded")
        self.apply_scale()

    # ------------------------------------------------------------------ text size
    def step_scale(self, d: int) -> None:
        self.set_scale(M.SCALE + 0.1 * d)

    def set_scale(self, s: float) -> None:
        M.set_scale(s)
        self.apply_scale()
        self.scale_changed.emit(M.SCALE)

    def apply_scale(self) -> None:
        self.setStyleSheet(build_style())
        px = M.px
        for b in self.btn.values():
            b.setMinimumHeight(px(48))
        for w in (self.undo_btn, self.next_btn, self.export_btn):
            w.setMinimumHeight(px(48))
        self.trend.setMinimumHeight(px(88))
        self.canvas.update()
        self.trend.update()

    @staticmethod
    def _muted(text: str) -> QLabel:
        lb = QLabel(text)
        lb.setObjectName("muted")
        return lb

    # ------------------------------------------------------------------ setup
    def _choose_queue(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open queue", common.last_dir(), "Queue (*.csv)")
        if path:
            self.load_queue(path)

    def load_queue(self, path) -> None:
        try:
            q = pd.read_csv(path)
            missing = {"window_id", "case_id", "block_start_s", "block_end_s", "rater2"} - set(q.columns)
            if missing:
                raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
            if q.window_id.duplicated().any():
                raise ValueError("window_id values are not unique")
        except Exception as exc:
            common.warn(self, "Queue not usable", f"This file is not a valid queue ({exc}).")
            return
        self.queue_path, self.queue = Path(path), q.set_index("window_id", drop=False)
        self.state_lbl.setText(f"Queue loaded · {len(q)} windows")
        self.status.setText(f"{len(q)} windows. Enter your rater ID, press Start")

    def _choose_pack(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Offline pack folder", common.last_dir())
        if folder:
            self.use_pack(folder)

    def use_pack(self, folder) -> None:
        try:
            pack = SRC.PackSource(folder)
        except Exception as exc:
            common.warn(self, "Pack not usable", f"This folder is not a valid pack ({exc}).")
            return
        self._source_factory = lambda research, _p=pack: _p
        self.research_chk.setChecked(False)
        self.research_chk.setEnabled(False)
        self.status.setText(f"Offline pack in use ({pack.manifest.get('n_windows')} windows). No drug data present.")

    def start(self) -> None:
        if self.queue is None:
            common.warn(self, "No queue", "Open a queue file first.")
            return
        rater = self.rater_edit.text().strip()
        if not rater:
            common.warn(self, "Rater ID needed", "Enter a rater ID (for example your initials).")
            return
        self.research = self.research_chk.isChecked()
        if self.research and not common.confirm(
                self, "Research mode", "Research mode shows drug traces. Labels made this way are flagged and should "
                                       "not be used as blinded labels. Continue?"):
            return
        role = int(self.role_box.currentData())
        try:
            qh = ST.queue_hash(self.queue)
            path = self.queue_path.parent / f"labels_{rater}.sqlite"
            if self.store:
                self.store.close()
            self.store = ST.LabelStore(path, rater, qh)
        except ValueError as exc:
            common.warn(self, "Cannot start", str(exc))
            return
        self.order = ST.window_order(self.queue, rater, role)
        if not self.order:
            common.warn(self, "Nothing to label", "This queue has no windows for the chosen role.")
            return
        self.source = self._source_factory(self.research)
        self._build_track_boxes()
        self._prefetched = set()
        done = self.store.final_labels()
        self.progress.setRange(0, len(self.order))
        self.setup_btn.setChecked(False)
        self._goto(next((i for i, w in enumerate(self.order) if w not in done), len(self.order)))

    def _build_track_boxes(self) -> None:
        while self.track_row.count():
            it = self.track_row.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().setParent(None)
                it.widget().deleteLater()
        self.track_boxes = {}
        for lg in SRC.lane_map(self.research):
            b = QPushButton(M.LANE_TITLES.get(lg, lg))
            b.setCheckable(True)
            b.setChecked(lg in SRC.DEFAULT_LOGICAL)
            b.toggled.connect(lambda _on, k=lg: self._track_toggled(k))
            self.track_boxes[lg] = b
            self.track_row.addWidget(b)

    # ------------------------------------------------------------------ navigation
    def row(self, i: Optional[int] = None):
        return self.queue.loc[self.order[self.pos if i is None else i]]

    def _goto(self, i: int) -> None:
        self._token += 1
        self._ready = False
        self._pause()
        self._set_enabled(False)
        done = self.store.final_labels()
        self.progress.setValue(sum(1 for w in self.order if w in done))
        if i >= len(self.order):
            self._finished = True
            self.pos = len(self.order) - 1
            self.counter.setText(f"{len(self.order)} / {len(self.order)}")
            self.cur_lbl.setText("")
            self.status.setText(f"All {len(self.order)} windows labelled. Use Export… (Undo to review).")
            self._show_idle("All windows labelled")
            self._led(M.GREEN, "Complete")
            self.undo_btn.setEnabled(True)
            self.export_btn.setEnabled(True)
            return
        self._finished = False
        self.pos = max(0, i)
        self.spans = list(self.store.current_spans(self.order[self.pos]))      # re-scoring starts from the earlier marks
        self.trend.set_spans([])
        cur = self.store.current(self.order[self.pos])
        self.counter.setText(f"{self.pos + 1} / {len(self.order)}")
        self.cur_lbl.setText(f"saved: {LABEL_TEXT[cur]}" if cur else "")
        self._load_data(restart=True)

    def _logicals_needed(self) -> list[str]:
        return self.selected() + SRC.CORE_NUMERICS

    def _load_data(self, restart: bool) -> None:
        """Fetch the chosen lanes and the numerics for the current window, then (re)draw."""
        row, token, src = self.row(), self._token, self.source
        need = self._logicals_needed()
        keep_t = self.t_play
        self._show_idle("Loading…")
        self._begin_loading()
        self._led(M.AMBER, "Loading")

        def work(progress, cancel):
            return src.prepare(row, need, cancel, progress)

        def done(res):
            if token != self._token:
                return
            self._end_loading()
            self.available = res
            b0, b1 = float(row["block_start_s"]), float(row["block_end_s"])
            self.block = (b0, b1)
            self.data = {}
            for lg in need:
                lead = NUMERIC_LEAD_S if lg.startswith("n.") else LANE_LEAD_S
                td = src.get(row, lg, b0 - lead, b1) if not lg.startswith("n.") else src.get(row, lg, b1 - lead, b1)
                if td is not None and len(td.t):
                    self.data[lg] = td
            if restart or not (b0 <= keep_t <= b1):
                self.t_play, self.max_play = b0, b0
            else:
                self.t_play = keep_t
            self._build_view()
            self._ready = True
            self._shown_at = time.monotonic() if restart else self._shown_at
            self._set_enabled(True)
            self.status.setText("Drag on the trend to mark   1 likely · 2 unlikely   Enter save   Space play   U undo")
            self._led(M.GREEN, "Ready")
            if restart and self.autoplay.isChecked():
                self.play()
            self._prefetch()

        def failed(msg):
            if token == self._token:
                self._end_loading()
                self._show_idle("Could not load this window")
                self.status.setText(msg)
                self._led(M.RED, "Error")
                self.undo_btn.setEnabled(self.pos > 0)
                self.export_btn.setEnabled(True)

        run_task(self, work, done, on_error=failed, on_progress=lambda m, t=token: self._load_progress(m, t))

    def _begin_loading(self) -> None:
        self.canvas.message = "Loading window…"
        self.canvas.load_frac = -1.0
        self._load_anim.start()

    def _end_loading(self) -> None:
        self.canvas.load_frac = None
        self._load_anim.stop()

    def _load_progress(self, msg: str, token: int) -> None:
        """Turn the data layer's progress text into the loading bar (download size when known)."""
        if token != self._token:
            return
        m = re.search(r"(\d+) / (\d+) MB", msg)
        if m and int(m.group(2)) > 0:
            a, b = int(m.group(1)), int(m.group(2))
            self.canvas.load_frac = min(a / b, 1.0)
            self.canvas.message = f"Downloading case data   {a} / {b} MB   ({100 * a // b}%)"
        elif msg.startswith("Downloading case"):
            self.canvas.load_frac = -1.0
            self.canvas.message = "Downloading case data…"
        elif msg.startswith("Reading"):
            self.canvas.load_frac = -1.0
            self.canvas.message = "Reading downloaded data…"
        else:
            self.canvas.load_frac = -1.0
            self.canvas.message = "Preparing window…"
        self.canvas.update()

    def _prefetch(self) -> None:
        if not hasattr(self.source, "_store"):
            return                                       # packs need no prefetch
        need = self._logicals_needed()
        for j in (self.pos + 1, self.pos + 2):
            if j >= len(self.order):
                break
            row = self.row(j)
            if row["case_id"] in self._prefetched or row["case_id"] == self.row()["case_id"]:
                continue
            self._prefetched.add(row["case_id"])
            run_task(self, lambda progress, cancel, r=row: self.source.prepare(r, need, cancel, progress),
                     lambda _res: None, on_error=lambda _m: None)

    def set_brush(self, kind: str) -> None:
        """Kind for new sections (and for the selected one): likely nociception or unlikely / no nociception."""
        self.brush = kind
        self.btn[kind].setChecked(True)
        self.trend.set_brush(kind)

    def save_window(self) -> None:
        """Save the marked sections (unmarked time = not sure) and go to the next unlabelled window."""
        if not self._ready or self.store is None:
            return
        wid = self.order[self.pos]
        b0, b1 = self.block
        spans = [(round(a, 2), round(b, 2), k) for a, b, k in self.spans]
        unchanged = self.store.current(wid) is not None and \
            [(round(a, 2), round(b, 2), k) for a, b, k in self.store.current_spans(wid)] == spans
        if unchanged:                                    # reviewing an already-saved window: just step forward
            self._goto(self.pos + 1)
            return
        spent = time.monotonic() - self._shown_at
        viewed = float(np.clip((self.max_play - b0) / (b1 - b0), 0.0, 1.0)) if b1 > b0 else float("nan")
        self.store.add(wid, None, time_spent_s=spent, sweep_s=self.sweep_s, trend_span_s=self.trend_span_s,
                       viewed_frac=viewed, tracks_shown=",".join(self.selected()),
                       panels_shown=",".join(self.panels_shown()), research_mode=self.research, spans=spans,
                       block_s=b1 - b0)
        done = self.store.final_labels()
        nxt = next((i for i in range(self.pos + 1, len(self.order)) if self.order[i] not in done), len(self.order))
        self._goto(nxt)

    def undo(self) -> None:
        if self.store is None or not self.order:
            return
        if self._finished:
            self._goto(self.pos)                         # review the last window
        elif self.pos > 0:
            self._goto(self.pos - 1)

    def next(self) -> None:
        self.save_window()

    def _set_enabled(self, on: bool) -> None:
        for b in self.btn.values():
            b.setEnabled(on)
        started = self.store is not None
        self.undo_btn.setEnabled(on and self.pos > 0)
        self.next_btn.setEnabled(on and started and 0 <= self.pos < len(self.order))
        self.export_btn.setEnabled(started)
        for w in (self.play_btn, self.restart_btn):
            w.setEnabled(on)

    def _led(self, colour: str, text: str) -> None:
        self.led.setStyleSheet(f"color:{colour}; font-size:16px; background:transparent;")
        self.state_lbl.setText(text)

    # ------------------------------------------------------------------ playback
    def play(self) -> None:
        if not self._ready:
            return
        if self.t_play >= self.block[1] - 1e-6:
            self.scrub(self.block[0])
        self.playing = True
        self._last_tick = time.monotonic()
        self.play_btn.setText("⏸  Pause")
        self.timer.start()

    def _pause(self) -> None:
        self.playing = False
        self.timer.stop()
        self.play_btn.setText("▶  Play")

    def toggle_play(self) -> None:
        if self.playing:
            self._pause()
        else:
            self.play()

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        self.advance(dt * self.speed)

    def advance(self, seconds: float) -> None:
        """Move the playhead by `seconds` (negative = back). Clamped to the labelled block; pauses at its end."""
        if not self._ready:
            return
        self.scrub(self.t_play + seconds)
        if self.playing and self.t_play >= self.block[1] - 1e-6:
            self._pause()

    def scrub(self, t: float) -> None:
        if not self._ready and not self.data:
            return
        b0, b1 = self.block
        self.t_play = float(min(max(t, b0), b1))
        self.max_play = max(self.max_play, self.t_play)
        self._refresh_playhead()

    def _speed_changed(self, _i: int) -> None:
        self.speed = float(self.speed_box.currentData())

    def _step_speed(self, d: int) -> None:
        self.speed_box.setCurrentIndex(min(max(self.speed_box.currentIndex() + d, 0), len(SPEEDS) - 1))

    def _sweep_changed(self, _i: int) -> None:
        self.sweep_s = float(self.sweep_box.currentData())
        self.canvas.set_sweep(self.sweep_s)

    def _step_sweep(self, d: int) -> None:
        self.sweep_box.setCurrentIndex(min(max(self.sweep_box.currentIndex() + d, 0), len(SWEEPS) - 1))

    def _trend_changed(self, _i: int) -> None:
        self.trend_span_s = float(self.trend_box.currentData()) * 60.0
        if self.data:
            self._build_trend()

    # ------------------------------------------------------------------ panels / tracks
    def selected(self) -> list[str]:
        return [k for k, cb in self.track_boxes.items() if cb.isChecked()] or list(SRC.DEFAULT_LOGICAL)

    def panels_shown(self) -> list[str]:
        """Numeric panels visible beside the selected lanes (logged with every label)."""
        out = []
        for lg in self.selected():
            out += [n for n, key in self.PANEL_FIELDS.get(lg, ()) if key is None or key in self.data]
        return out

    # lane -> [(panel name, numeric track that must exist for it to be shown)]
    PANEL_FIELDS = {"ECG": (("HR", "n.HR"),), "MAP": (("ABP", "n.SBP"), ("MAP", "n.MAP"), ("NIBP", "n.NIBP_SBP")), "CO2": (("EtCO2", "n.EtCO2"),),
                    "Pleth": (("SpO2", "n.SpO2"),), "EEG": (("BIS", "n.BIS"), ("SR", "n.SR"), ("SEF", "n.SEF"), ("MF", "n.MF"))}

    def _reload_keep(self) -> None:
        if self.store is not None and self.order and not self._finished and 0 <= self.pos < len(self.order):
            self._token += 1
            self._ready = False
            self._set_enabled(False)
            was = self.playing
            self._pause()
            self._load_data(restart=False)
            if was:
                QTimer.singleShot(0, lambda: None)

    def _track_toggled(self, key: str) -> None:
        cap = MAX_TRACKS_RESEARCH if self.research else MAX_TRACKS
        n = sum(c.isChecked() for c in self.track_boxes.values())
        cb = self.track_boxes[key]
        if cb.isChecked() and n > cap:
            cb.blockSignals(True); cb.setChecked(False); cb.blockSignals(False)
            self.status.setText(f"At most {cap} tracks can be shown at once.")
            return
        if not cb.isChecked() and n < MIN_TRACKS:
            cb.blockSignals(True); cb.setChecked(True); cb.blockSignals(False)
            self.status.setText(f"At least {MIN_TRACKS} tracks must stay selected.")
            return
        self._reload_keep()

    # ------------------------------------------------------------------ drawing
    def _show_idle(self, text: str) -> None:
        self.canvas.message = text
        self.canvas.set_lanes([])
        self.trend.set_series([])
        self.clock.setText("")

    def _build_view(self) -> None:
        lanes = []
        for lg in self.selected():
            td = self.data.get(lg)
            if td is None:
                lanes.append(M.Lane(lg, np.array([]), np.array([]), "waveform", available=lg in self.available))
                continue
            kind = "numeric" if td.kind == KIND_NUMERIC else "waveform"
            lo, hi = M.auto_range(td.v, kind)
            lanes.append(M.Lane(lg, td.t, td.v, kind, td.unit, lo, hi))
        self.canvas.set_sweep(self.sweep_s)
        self.canvas.set_lanes(lanes)
        self._build_trend()
        self._refresh_playhead()

    def _build_trend(self) -> None:
        b0, b1 = self.block
        series = []
        for name, lg, col in (("HR", "n.HR", M.GREEN), ("MAP", "n.MAP", M.RED), ("BIS", "n.BIS", M.YELLOW)):
            td = self.data.get(lg)
            series.append((name, col, td.t if td else None, td.v if td else None))
        self.trend.set_series(series)
        self.trend.set_range((b1 - max(self.trend_span_s, b1 - b0), b1), (b0, b1))
        self.trend.set_spans(self.spans)
        self._spans_changed(self.trend.get_spans())

    def _spans_changed(self, spans) -> None:
        self.spans = [(float(a), float(b), k) for a, b, k in spans]
        n = len(self.spans)
        nz = sum(b - a for a, b, k in self.spans if k == "nociceptive")
        nn = sum(b - a for a, b, k in self.spans if k == "not_nociceptive")
        b0, b1 = self.block
        self.marks_lbl.setText(f"likely {nz:.0f} s  ·  unlikely {nn:.0f} s  ·  not sure {max(b1 - b0 - nz - nn, 0):.0f} s"
                               if self.data else "")
        self.clear_marks_btn.setEnabled(n > 0)

    def _val(self, lg: str, max_age: float = NUMERIC_MAX_AGE_S) -> Optional[float]:
        td = self.data.get(lg)
        return None if td is None else M.value_at(td.t, td.v, self.t_play, max_age)

    def _side_lines(self, lane: M.Lane) -> list:
        """Numbers shown beside a lane at the playhead (causal: latest value no newer than the playhead)."""
        v = self._val
        dash = "--"
        if lane.key == "ECG":
            hr = v("n.HR")
            return [("HR  /min", 14, M.GREEN, True), (dash if hr is None else f"{hr:.0f}", 44, M.GREEN, True)]
        if lane.key == "MAP":
            sb, db, mp = v("n.SBP"), v("n.DBP"), v("n.MAP")
            main = dash if sb is None or db is None else f"{sb:.0f}/{db:.0f}"
            out = [("ABP  mmHg", 14, M.RED, True), (main, 38, M.RED, True),
                   ("MAP " + (dash if mp is None else f"{mp:.0f}"), 24, M.RED, True)]
            if "n.NIBP_SBP" in self.data:                    # cuff reading, held until the next measurement
                ns, nd, nm = (v(k, NIBP_MAX_AGE_S) for k in ("n.NIBP_SBP", "n.NIBP_DBP", "n.NIBP_MAP"))
                txt = dash if ns is None or nd is None else f"{ns:.0f}/{nd:.0f}" + ("" if nm is None else f" ({nm:.0f})")
                out.append(("NIBP " + txt, 18, M.RED, False))
            return out
        if lane.key == "CO2":
            et = v("n.EtCO2")
            return [("EtCO₂  mmHg", 14, M.TEXT, True), (dash if et is None else f"{et:.0f}", 44, M.TEXT, True)]
        if lane.key == "Pleth":
            sp = v("n.SpO2")
            return [("SpO₂  %", 14, M.BLUE, True), (dash if sp is None else f"{sp:.0f}", 44, M.BLUE, True)]
        if lane.key == "EEG":
            bis, sr, sef = v("n.BIS"), v("n.SR"), v("n.SEF")
            out = [("BIS", 14, M.YELLOW, True), (dash if bis is None else f"{bis:.0f}", 44, M.YELLOW, True),
                   ("SR  " + (dash if sr is None else f"{sr:.0f} %"), 20, M.YELLOW, False)]
            if "n.SEF" in self.data:
                out.append(("SEF " + (dash if sef is None else f"{sef:.1f} Hz"), 20, M.YELLOW, False))
            if "n.MF" in self.data:
                mf = v("n.MF")
                out.append(("MF  " + (dash if mf is None else f"{mf:.1f} Hz"), 20, M.YELLOW, False))
            return out
        x = M.value_at(lane.t, lane.v, self.t_play, NUMERIC_MAX_AGE_S) if lane.kind == "numeric" else None
        return [(lane.title, 14, lane.colour, True), (dash if x is None else f"{x:.2f}", 34, lane.colour, True)]

    def _refresh_playhead(self) -> None:
        self.canvas.set_playhead(self.t_play)
        self.trend.set_playhead(self.t_play)
        for ln in self.canvas.lanes:
            ln.side = self._side_lines(ln)
        self.canvas.update()
        b0, b1 = self.block
        self.clock.setText(f"{self.t_play - b0:5.0f} s / {b1 - b0:.0f} s   |   {self.speed:g}×")

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        if self.store is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export labels to folder", common.last_dir())
        if folder:
            self.export_to(folder)

    def export_to(self, folder) -> dict:
        res = ST.export_labels(self.store, self.queue.reset_index(drop=True), folder)
        common.info(self, "Labels exported", f"{res['n_labelled']} labelled windows.\n{res['labels']}\n{res['revisions']}")
        return res
