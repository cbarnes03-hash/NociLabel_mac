"""Anaesthetic-monitor style widgets (custom painted, no matplotlib): scrolling waveform lanes with numeric side panels
and a trend strip. They know nothing about VitalDB; the labelling page feeds them arrays.

Performance notes (measured): wide antialiased strokes dominate paint time, so lanes are drawn with a thin antialiased
pen plus a short bright "scan head" at the leading edge instead of a full-length glow, and a governor switches
antialiasing off if frames get slow.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

# --- palette -----------------------------------------------------------------------------------------------
BG0, BG1, BG2 = "#04090E", "#0A141D", "#0F1E2B"
LINE, GRID, GRID_MAJOR = "#1A2D3F", "#0F1D2A", "#18293A"
TEXT, MUTED, DIM = "#E4EEF6", "#A3B8C9", "#6E8498"
CYAN, GREEN, RED, AMBER, YELLOW, VIOLET, BLUE = "#21D4FD", "#2DFF8F", "#FF4D5E", "#FFB020", "#FFD84D", "#B388FF", "#35C8FF"

LANE_COLOURS = {"ECG": GREEN, "MAP": RED, "Pleth": BLUE, "CO2": "#E8EEF3", "EEG": YELLOW,
                "Propofol Ce": AMBER, "Remifentanil Ce": VIOLET}
LANE_TITLES = {"ECG": "ECG II", "MAP": "ABP", "Pleth": "PLETH", "CO2": "CO₂", "EEG": "EEG",
               "Propofol Ce": "PROPOFOL Ce", "Remifentanil Ce": "REMIFENTANIL Ce"}


SCALE = 1.0                                   # user text-size factor (A- / A+); applied by every font helper
MONO_CSS = "'Cascadia Mono','Consolas','SF Mono','Menlo','DejaVu Sans Mono','Liberation Mono',monospace"
UI_CSS = "'Segoe UI','Inter','SF Pro Text','Helvetica Neue','Noto Sans','DejaVu Sans',sans-serif"


def set_scale(s: float) -> None:
    global SCALE
    SCALE = float(min(max(s, 0.8), 1.8))


def px(n: float) -> int:
    return max(1, int(round(n * SCALE)))


def mono_font(px_: int, bold: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(["Cascadia Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Liberation Mono", "monospace"])
    f.setPixelSize(px(px_))
    f.setBold(bold)
    f.setStyleHint(QFont.Monospace)
    return f


def ui_font(px_: int, bold: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Noto Sans", "DejaVu Sans"])
    f.setPixelSize(px(px_))
    f.setBold(bold)
    return f


def value_at(t: np.ndarray, v: np.ndarray, t_now: float, max_age_s: float) -> Optional[float]:
    """Latest finite sample at or before t_now (causal) that is no older than max_age_s, else None."""
    if t is None or len(t) == 0:
        return None
    i = int(np.searchsorted(t, t_now, side="right")) - 1
    while i >= 0 and not np.isfinite(v[i]):
        i -= 1
        if i >= 0 and t_now - t[i] > max_age_s:
            return None
    if i < 0 or t_now - t[i] > max_age_s:
        return None
    return float(v[i])


def polyline(t: np.ndarray, v: np.ndarray, x0: float, x1: float, width_px: int):
    """Samples in [x0, x1] as (t, v). Dense data (> 2 samples per pixel) becomes a min/max envelope per pixel column
    so spikes (R waves) are never lost."""
    lo, hi = np.searchsorted(t, [x0, x1], side="left")[0], np.searchsorted(t, x1, side="right")
    tt, vv = t[lo:hi], v[lo:hi]
    ok = np.isfinite(vv)
    tt, vv = tt[ok], vv[ok]
    if len(tt) <= 2 * max(width_px, 1):
        return tt, vv
    col = np.minimum(((tt - x0) / (x1 - x0) * width_px).astype(int), width_px - 1)
    idx = np.r_[0, np.nonzero(np.diff(col))[0] + 1]
    mn, mx = np.minimum.reduceat(vv, idx), np.maximum.reduceat(vv, idx)
    xs = np.repeat(tt[idx], 2)
    ys = np.empty(2 * len(idx))
    ys[0::2], ys[1::2] = mn, mx
    return xs, ys


def _poly(xs: np.ndarray, ys: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(a, b) for a, b in zip(xs.tolist(), ys.tolist())])


def _segments(xs: np.ndarray, gap: float):
    """Split at time gaps so dropouts are not bridged by a straight line."""
    if len(xs) < 2:
        return [(0, len(xs))]
    cuts = np.nonzero(np.diff(xs) > gap)[0] + 1
    b = np.r_[0, cuts, len(xs)]
    return list(zip(b[:-1], b[1:]))


@dataclass
class Lane:
    key: str
    t: np.ndarray
    v: np.ndarray
    kind: str                     # "waveform" | "numeric"
    unit: str = ""
    lo: float = 0.0
    hi: float = 1.0
    available: bool = True
    side: list = field(default_factory=list)     # numeric panel beside the lane: [(text, size_px, colour, bold)]

    @property
    def colour(self) -> str:
        return LANE_COLOURS.get(self.key, TEXT)

    @property
    def title(self) -> str:
        return LANE_TITLES.get(self.key, self.key.upper())


def auto_range(v: np.ndarray, kind: str) -> tuple[float, float]:
    """Fixed per-window scale (monitors do not rescale every frame). Waveforms keep their peaks."""
    f = v[np.isfinite(v)]
    if len(f) == 0:
        return 0.0, 1.0
    lo, hi = (np.min(f), np.max(f)) if kind == "numeric" else np.percentile(f, [0.1, 99.9])
    pad = 0.15 * (hi - lo) if hi > lo else 1.0
    return float(lo - pad), float(hi + pad)


class MonitorCanvas(QWidget):
    """Scrolling lanes: the newest sample is at the right edge, `sweep_s` seconds are visible."""

    @property
    def AXIS_H(self) -> int:
        return px(28)

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setMinimumHeight(240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lanes: list[Lane] = []
        self.t_play = 0.0
        self.sweep_s = 30.0
        self.antialias = True
        self._ema_ms = 0.0
        self.message = "No window loaded"
        self.load_frac: Optional[float] = None        # None: no bar; 0..1: determinate; <0: indeterminate

    def set_lanes(self, lanes: list[Lane]) -> None:
        self.lanes = lanes
        self.update()

    def set_playhead(self, t: float) -> None:
        self.t_play = float(t)
        self.update()

    def set_sweep(self, seconds: float) -> None:
        self.sweep_s = float(seconds)
        self.update()

    def paintEvent(self, _ev) -> None:
        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, self.antialias)
        p.fillRect(self.rect(), QColor(BG0))
        W, H = self.width(), self.height() - self.AXIS_H
        n = len(self.lanes)
        if n == 0:
            p.setPen(QColor(MUTED))
            p.setFont(ui_font(18))
            if self.load_frac is None:
                p.drawText(self.rect(), Qt.AlignCenter, self.message)
            else:
                bw, bh = min(560.0, W * 0.62), 14.0
                bx, by = (W - bw) / 2, self.height() / 2 + 4
                p.drawText(QRectF(0, by - 52, W, 40), Qt.AlignCenter, self.message)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(BG2))
                p.drawRoundedRect(QRectF(bx, by, bw, bh), 7, 7)
                p.setBrush(QColor(CYAN))
                if self.load_frac >= 0:
                    p.drawRoundedRect(QRectF(bx, by, max(bh, bw * min(self.load_frac, 1.0)), bh), 7, 7)
                else:                                      # indeterminate: a segment sliding back and forth
                    seg = bw * 0.3
                    ph = (time.monotonic() * 0.9) % 2.0
                    ph = ph if ph < 1.0 else 2.0 - ph
                    p.drawRoundedRect(QRectF(bx + (bw - seg) * ph, by, seg, bh), 7, 7)
            p.end()
            return
        Wfull = W
        W = Wfull - self.side_w                          # waveform area; the rest holds the numeric panels
        x0, x1 = self.t_play - self.sweep_s, self.t_play
        lane_h = H / n
        step = 1.0 if self.sweep_s <= 40 else 5.0
        px = lambda t: (t - x0) / self.sweep_s * W

        k = np.ceil(x0 / step) * step
        while k <= x1:                                   # grid scrolls with the data (sense of motion)
            major = abs((k / step) % 5) < 1e-6
            p.setPen(QPen(QColor(GRID_MAJOR if major else GRID), 1))
            p.drawLine(QPointF(px(k), 0), QPointF(px(k), H))
            k += step
        for i, lane in enumerate(self.lanes):
            top = i * lane_h
            if i:
                p.setPen(QPen(QColor(LINE), 1))
                p.drawLine(QPointF(0, top), QPointF(Wfull, top))
            self._draw_lane(p, lane, top, lane_h, W, x0, x1)
            self._draw_title(p, lane, top)
            self._draw_side(p, lane, top, lane_h, W, Wfull - W)

        p.setPen(QColor(DIM))
        p.setFont(mono_font(13))
        for s in range(0, int(self.sweep_s) + 1, 10 if self.sweep_s <= 60 else 20):
            label = "now" if s == 0 else f"-{s}s"
            x = W - s / self.sweep_s * W
            r = QRectF(x - 40, H + 4, 80, 20)
            if s == 0:
                r = QRectF(W - 82, H + 4, 80, 20)
            elif s == int(self.sweep_s):
                r = QRectF(4, H + 4, 80, 20)
            p.drawText(r, Qt.AlignRight if s == 0 else (Qt.AlignLeft if s == int(self.sweep_s) else Qt.AlignHCenter), label)
        p.end()
        ms = (time.perf_counter() - t0) * 1000
        self._ema_ms = ms if self._ema_ms == 0 else 0.9 * self._ema_ms + 0.1 * ms
        if self.antialias and self._ema_ms > 45:         # governor: slow machine -> cheaper strokes
            self.antialias = False

    @property
    def side_w(self) -> int:
        return px(230) if self.lanes else 0

    def _draw_side(self, p: QPainter, lane: Lane, top: float, h: float, x: float, w: float) -> None:
        """Numeric panel in line with its waveform, like the right-hand column of a bedside monitor."""
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BG1))
        p.drawRect(QRectF(x, top + 1, w, h - 1))
        p.setPen(QPen(QColor(LINE), 1))
        p.drawLine(QPointF(x, top), QPointF(x, top + h))
        if not lane.side:
            return
        inner_w, inner_h = w - 28, h - 10
        k = 1.0
        for _ in range(2):                                # shrink to fit the lane height and the panel width
            fonts = [mono_font(max(8, int(sz * k)), bold) for _t, sz, _c, bold in lane.side]
            heights = [QFontMetrics(f).height() for f in fonts]
            widths = [QFontMetrics(f).horizontalAdvance(t) for f, (t, _s, _c, _b) in zip(fonts, lane.side)]
            k *= min(1.0, inner_h / max(sum(heights), 1), inner_w / max(max(widths), 1))
        y = top + (h - sum(heights)) / 2
        for f, hh, (text, _sz, colour, _b) in zip(fonts, heights, lane.side):
            p.setFont(f)
            p.setPen(QColor(colour))
            p.drawText(QRectF(x + 14, y, inner_w, hh), Qt.AlignLeft | Qt.AlignVCenter, text)
            y += hh

    def _draw_title(self, p: QPainter, lane: Lane, top: float) -> None:
        col = QColor(lane.colour)
        p.setFont(mono_font(14, True))
        title = lane.title + (f"  {lane.unit}" if lane.unit else "")
        tw = p.fontMetrics().horizontalAdvance(title) + 16
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(4, 9, 14, 220))                 # plate so the title never sits on the trace
        p.drawRoundedRect(QRectF(6, top + 4, tw, 24), 6, 6)
        p.setPen(col)
        p.drawText(QRectF(14, top + 5, tw, 22), Qt.AlignLeft | Qt.AlignVCenter, title)

    def _draw_lane(self, p: QPainter, lane: Lane, top: float, h: float, W: int, x0: float, x1: float) -> None:
        col = QColor(lane.colour)
        if not lane.available or lane.t is None or len(lane.t) == 0:
            p.setPen(QColor(MUTED))
            p.setFont(ui_font(15))
            p.drawText(QRectF(0, top, W, h), Qt.AlignCenter, "not recorded in this case" if not lane.available else "no data")
            return
        xs, ys = polyline(lane.t, lane.v, x0, x1, W)
        if len(xs) == 0:
            p.setPen(QColor(MUTED))
            p.setFont(ui_font(15))
            p.drawText(QRectF(0, top, W, h), Qt.AlignCenter, "no data in this window")
            return
        pad = 0.06 * h
        span = (lane.hi - lane.lo) or 1.0
        X = (xs - x0) / self.sweep_s * W
        Y = np.clip(top + pad + (1.0 - (ys - lane.lo) / span) * (h - 2 * pad), top + 1, top + h - 1)
        if lane.kind == "numeric":                       # step-after, like monitor trend digits
            X, Y = np.repeat(X, 2)[1:], np.repeat(Y, 2)[:-1]
        gap = (W / self.sweep_s) * 8 if lane.kind == "numeric" else (W / self.sweep_s) * 1.5
        dim = QColor(col)
        dim.setAlpha(215)
        p.setPen(QPen(dim, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for a, b in _segments(X, gap):
            if b - a >= 2:
                p.drawPolyline(_poly(X[a:b], Y[a:b]))
        lead = X > W - 0.07 * W                          # bright scan head on the newest ~7%
        if lead.sum() >= 2:
            bright = QColor(col).lighter(150)
            glow = QColor(col)
            glow.setAlpha(70)
            for pen in (QPen(glow, 4.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin),
                        QPen(bright, 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)):
                p.setPen(pen)
                p.drawPolyline(_poly(X[lead], Y[lead]))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(col).lighter(170))
        p.drawEllipse(QPointF(X[-1], Y[-1]), 3.0, 3.0)


class TrendStrip(QWidget):
    """Trend line (HR / MAP / BIS) at the foot of the screen, with the labelled block shaded and the playhead.

    The anaesthetist marks sections *on this strip*, each as likely nociception (red) or unlikely / no nociception
    (green); anything left unmarked counts as "not sure":
      * drag on empty space ........ draw a new section in the current brush (a plain click makes a short one)
      * drag a section ............. move it;  drag its edge ... resize it;  right-click ... remove it
      * drag the cyan playhead, or click the time axis under the traces, to scrub
    Any number of sections may be placed. Same-kind overlaps merge; a new section cuts into an overlapping section of
    the other kind. Sections stay inside the labelled block."""

    scrubbed = Signal(float)
    spans_changed = Signal(list)
    MIN_SPAN_S = 3.0
    DEFAULT_SPAN_S = 20.0
    HANDLE_PX = 7.0
    KINDS = ("nociceptive", "not_nociceptive")
    MARK = {"nociceptive": ((255, 96, 96, 46), (255, 120, 120, 215)),          # (fill rgba, edge rgba)
            "not_nociceptive": ((45, 255, 143, 38), (70, 230, 150, 215))}

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(88)
        self.setMaximumHeight(130)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.setToolTip("Drag on the trend to mark a section (add as many as you need). Choose the kind with 1 (likely\n"
                        "nociception) or 2 (unlikely / none); pressing 1 or 2 also changes the selected section.\n"
                        "Anything you leave unmarked counts as not sure.\n"
                        "Drag a mark to move it, drag its edges to resize it, right-click to remove it.\n"
                        "Drag the cyan playhead, or click the time axis, to scrub.")
        self.series: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        self.span = (0.0, 600.0)
        self.block = (0.0, 0.0)
        self.t_play = 0.0
        self.end_t = 0.0
        self.spans: list[list] = []                       # [start_s, end_s, kind]
        self.brush = "nociceptive"                        # kind given to newly drawn sections
        self.sel = -1
        self._drag = None

    # ---- data
    def set_series(self, series) -> None:
        self.series = series
        self.update()

    def set_range(self, span: tuple[float, float], block: tuple[float, float]) -> None:
        self.span, self.block, self.end_t = span, block, block[1]
        self.update()

    def set_playhead(self, t: float) -> None:
        self.t_play = t
        self.update()

    def set_brush(self, kind: str) -> None:
        """Kind for new sections; also re-types the selected section."""
        if kind not in self.KINDS:
            return
        self.brush = kind
        if 0 <= self.sel < len(self.spans) and self.spans[self.sel][2] != kind:
            self.spans[self.sel][2] = kind
            self._resolve()
            self._changed()
        self.update()

    def set_spans(self, spans) -> None:
        self.spans = [[float(x[0]), float(x[1]), (x[2] if len(x) > 2 and x[2] in self.KINDS else "nociceptive")]
                      for x in spans]
        self.sel = -1
        self._drag = None
        self.update()

    def get_spans(self) -> list:
        return [(a, b, k) for a, b, k in sorted(self.spans)]

    def clear_spans(self) -> None:
        if self.spans:
            self.spans, self.sel = [], -1
            self._changed()

    def delete_selected(self) -> None:
        if 0 <= self.sel < len(self.spans):
            del self.spans[self.sel]
            self.sel = -1
            self._changed()

    def _changed(self) -> None:
        self.update()
        self.spans_changed.emit(self.get_spans())

    # ---- geometry
    def _geom(self):
        return 66.0, self.width() - 12.0, 8.0, self.height() - 26.0          # left, right, top, bottom

    def x_of(self, t: float) -> float:
        l, r, _t, _b = self._geom()
        s0, s1 = self.span
        return l + (t - s0) / (s1 - s0) * (r - l) if s1 > s0 else l

    def _t_of(self, x: float) -> float:
        l, r, _t, _b = self._geom()
        return self.span[0] + min(max((x - l) / (r - l), 0.0), 1.0) * (self.span[1] - self.span[0])

    def _clamp(self, t: float) -> float:
        return min(max(t, self.block[0]), self.block[1])

    def _hit(self, x: float, y: float):
        """What is under the pointer: ('axis'|'play'|'edge0'|'edge1'|'body'|'empty', span index)."""
        _l, _r, _top, bot = self._geom()
        if y > bot:
            return "axis", -1
        for i, (a, b, _k) in enumerate(self.spans):
            if abs(x - self.x_of(a)) <= self.HANDLE_PX:
                return "edge0", i
            if abs(x - self.x_of(b)) <= self.HANDLE_PX:
                return "edge1", i
        if abs(x - self.x_of(self.t_play)) <= self.HANDLE_PX:
            return "play", -1
        for i, (a, b, _k) in enumerate(self.spans):
            if self.x_of(a) < x < self.x_of(b):
                return "body", i
        return "empty", -1

    # ---- mouse
    def mousePressEvent(self, ev) -> None:
        x, y = ev.position().x(), ev.position().y()
        kind, i = self._hit(x, y)
        if ev.button() == Qt.RightButton:
            if i >= 0:
                self.sel = i
                self.delete_selected()
            return
        if ev.button() != Qt.LeftButton:
            return
        t = self._t_of(x)
        if kind in ("axis", "play"):
            self._drag = ("scrub",)
            self.scrubbed.emit(t)
        elif kind in ("edge0", "edge1"):
            self.sel, self._drag = i, (kind, i)
        elif kind == "body":
            self.sel, self._drag = i, ("move", i, t - self.spans[i][0])
        elif self.block[1] > self.block[0]:
            t = self._clamp(t)
            self.spans.append([t, t, self.brush])
            self.sel = len(self.spans) - 1
            self._drag = ("new", self.sel, t)
        self.update()

    def mouseMoveEvent(self, ev) -> None:
        x, y = ev.position().x(), ev.position().y()
        t = self._t_of(x)
        d = self._drag
        if d is None:
            kind, _i = self._hit(x, y)
            self.setCursor({"axis": Qt.PointingHandCursor, "play": Qt.SizeHorCursor, "edge0": Qt.SizeHorCursor,
                            "edge1": Qt.SizeHorCursor, "body": Qt.OpenHandCursor}.get(kind, Qt.CrossCursor))
            return
        if d[0] == "scrub":
            self.scrubbed.emit(t)
            return
        lo, hi = self.block
        sp = self.spans[d[1]]
        if d[0] == "new":
            a = d[2]
            sp[0], sp[1] = min(a, self._clamp(t)), max(a, self._clamp(t))
        elif d[0] == "edge0":
            sp[0] = min(max(t, lo), sp[1] - self.MIN_SPAN_S)
        elif d[0] == "edge1":
            sp[1] = max(min(t, hi), sp[0] + self.MIN_SPAN_S)
        elif d[0] == "move":
            w = sp[1] - sp[0]
            sp[0] = min(max(t - d[2], lo), hi - w)
            sp[1] = sp[0] + w
        self.update()

    def mouseReleaseEvent(self, ev) -> None:
        d, self._drag = self._drag, None
        if d is None or d[0] == "scrub" or ev.button() != Qt.LeftButton:
            return
        lo, hi = self.block
        sp = self.spans[d[1]]
        if sp[1] - sp[0] < self.MIN_SPAN_S:                      # a click, or a tiny drag: give it a usable width
            c = 0.5 * (sp[0] + sp[1])
            w = self.DEFAULT_SPAN_S if d[0] == "new" else self.MIN_SPAN_S
            sp[0] = min(max(c - w / 2, lo), max(lo, hi - w))
            sp[1] = min(sp[0] + w, hi)
        self._resolve()
        if d[0] == "new":
            self.sel = -1                  # a freshly drawn section is not selected: changing the brush must not retype it
        self._changed()

    def _resolve(self) -> None:
        """The selected section wins where kinds overlap (it cuts the other kind); same-kind overlaps and touching
        sections merge; slivers shorter than MIN_SPAN_S vanish. Keeps the selection on the section it was in."""
        if not (0 <= self.sel < len(self.spans)):
            keep, kk = None, None
        else:
            keep, kk = 0.5 * (self.spans[self.sel][0] + self.spans[self.sel][1]), self.spans[self.sel][2]
        top = list(self.spans[self.sel]) if keep is not None else None
        parts: list[list] = []
        for i, (a, b, k) in enumerate(self.spans):
            if top is not None and i != self.sel and k != top[2] and a < top[1] and b > top[0]:
                if a < top[0]:
                    parts.append([a, top[0], k])
                if b > top[1]:
                    parts.append([top[1], b, k])
            else:
                parts.append([a, b, k])
        out: list[list] = []
        for a, b, k in sorted(parts):
            if out and out[-1][2] == k and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b, k])
        self.spans = [x for x in out if x[1] - x[0] >= self.MIN_SPAN_S - 1e-9]
        self.sel = next((i for i, (a, b, k) in enumerate(self.spans) if keep is not None and k == kk and a <= keep <= b), -1)

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(BG1))
        l, r, top, bot = 66.0, self.width() - 12.0, 8.0, self.height() - 26.0
        s0, s1 = self.span
        if s1 <= s0:
            p.end()
            return
        X = lambda t: l + (t - s0) / (s1 - s0) * (r - l)
        b0, b1 = self.block
        p.fillRect(QRectF(X(b0), top, X(b1) - X(b0), bot - top), QColor(255, 176, 32, 28))
        for i, (a, b, k) in enumerate(self.spans):
            fill, edge = self.MARK[k]
            xa, xb = X(a), X(b)
            p.fillRect(QRectF(xa, top, xb - xa, bot - top), QColor(*fill))
            p.setPen(QPen(QColor(*edge), 2.2 if i == self.sel else 1.2))
            p.drawLine(QPointF(xa, top), QPointF(xa, bot))
            p.drawLine(QPointF(xb, top), QPointF(xb, bot))
            if i == self.sel:
                p.setBrush(QColor(*edge))
                for xx in (xa, xb):
                    p.drawRoundedRect(QRectF(xx - 3, 0.5 * (top + bot) - 9, 6, 18), 2, 2)
                p.setBrush(Qt.NoBrush)
        n = max(len(self.series), 1)
        band = (bot - top) / n
        for i, (name, colour, t, v) in enumerate(self.series):
            y0 = top + i * band
            p.setPen(QPen(QColor(LINE), 1))
            p.drawLine(QPointF(l, y0 + band), QPointF(r, y0 + band))
            p.setPen(QColor(colour))
            p.setFont(mono_font(13, True))
            p.drawText(QRectF(6, y0, 58, band), Qt.AlignVCenter | Qt.AlignLeft, name)
            if t is None or len(t) == 0:
                continue
            m = (t >= s0) & (t <= s1) & np.isfinite(v)
            if m.sum() < 2:
                continue
            tt, vv = t[m], v[m]
            lo, hi = float(np.min(vv)), float(np.max(vv))
            pad = 0.12 * (hi - lo) if hi > lo else 1.0
            Y = y0 + 3 + (1 - (vv - (lo - pad)) / ((hi + pad) - (lo - pad))) * (band - 6)
            pen = QPen(QColor(colour), 1.3)
            p.setPen(pen)
            for a, b in _segments(tt, 30.0):
                if b - a >= 2:
                    p.drawPolyline(_poly(X(tt[a:b]), Y[a:b]))
        p.setPen(QPen(QColor(CYAN), 1.6))
        xp = X(min(max(self.t_play, s0), s1))
        p.drawLine(QPointF(xp, top), QPointF(xp, bot))
        p.setBrush(QColor(CYAN))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(xp - 5, top - 1), QPointF(xp + 5, top - 1), QPointF(xp, top + 6)]))
        if not self.series:
            p.end()
            return
        p.setPen(QColor(DIM))
        p.setFont(mono_font(12))
        p.drawText(QRectF(r - 140, bot + 4, 140, 18), Qt.AlignRight, "window end")
        if abs(X(b0) - l) < 2:                                    # trend = exactly the labelled block
            p.drawText(QRectF(l, bot + 4, 140, 18), Qt.AlignLeft, "window start")
        else:
            p.drawText(QRectF(l, bot + 4, 140, 18), Qt.AlignLeft, _rel(s0 - self.end_t))
            p.drawText(QRectF(X(b0) - 70, bot + 4, 140, 18), Qt.AlignHCenter, "window start")
        if self.spans:
            nz = sum(b - a for a, b, k in self.spans if k == "nociceptive")
            nn = sum(b - a for a, b, k in self.spans if k == "not_nociceptive")
            p.setPen(QColor(*self.MARK["nociceptive"][1]))
            p.drawText(QRectF(l, bot + 4, (r - l) / 2 - 6, 18), Qt.AlignRight, f"likely {nz:.0f} s")
            p.setPen(QColor(*self.MARK["not_nociceptive"][1]))
            p.drawText(QRectF((r + l) / 2 + 6, bot + 4, (r - l) / 2 - 6, 18), Qt.AlignLeft, f"unlikely {nn:.0f} s")
        else:
            p.drawText(QRectF(l, bot + 4, r - l, 18), Qt.AlignHCenter, "drag here to mark a section")
        p.end()


def _rel(dt: float) -> str:
    m = abs(dt) / 60.0
    return f"-{m:.0f} min" if m >= 1 else f"-{abs(dt):.0f} s"
