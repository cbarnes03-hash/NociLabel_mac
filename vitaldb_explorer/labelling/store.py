"""Label storage: one SQLite file per rater, append-only.

Undo never deletes: going back and re-scoring adds a new revision; the FINAL label of a window is its latest
revision, and the full revision history is exported alongside. Raters work in separate files so neither can see
the other's labels; merge for analysis with `merge_exports`.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import rules as R

VIEWER_VERSION = "labeller-0.4"
LABELS = ("nociceptive", "not_nociceptive", "cannot_tell")
SPAN_KINDS = ("nociceptive", "not_nociceptive")          # a marked section; anything unmarked is "not sure"
BINARY = {"nociceptive": 1, "not_nociceptive": 0}          # cannot_tell -> NaN (not a training class)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS revisions(
  rev_id INTEGER PRIMARY KEY AUTOINCREMENT,
  window_id TEXT NOT NULL, rater_id TEXT NOT NULL,
  label TEXT NOT NULL CHECK(label IN ('nociceptive','not_nociceptive','cannot_tell')),
  revision INTEGER NOT NULL, ts_utc TEXT NOT NULL,
  time_spent_s REAL, sweep_s REAL, trend_span_s REAL, viewed_frac REAL,
  tracks_shown TEXT, panels_shown TEXT,
  research_mode INTEGER NOT NULL DEFAULT 0, viewer_version TEXT, queue_hash TEXT,
  spans_json TEXT, noci_s REAL, not_s REAL, unsure_s REAL,
  UNIQUE(window_id, rater_id, revision));
"""


def window_label(spans) -> str:
    """Window-level label derived from the marked sections: any likely-nociception section -> nociceptive; otherwise any
    unlikely section -> not_nociceptive; nothing marked -> cannot_tell. The sections themselves are the primary data."""
    kinds = {k for _a, _b, k in spans}
    return "nociceptive" if "nociceptive" in kinds else ("not_nociceptive" if kinds else "cannot_tell")


def span_totals(spans, block_s: float) -> tuple:
    noci = sum(b - a for a, b, k in spans if k == "nociceptive")
    notn = sum(b - a for a, b, k in spans if k == "not_nociceptive")
    return noci, notn, (max(block_s - noci - notn, 0.0) if block_s == block_s else float("nan"))


def _num(x: float):
    return None if x != x else float(x)


class LabelStore:
    def __init__(self, path, rater_id: str, queue_hash: str = ""):
        if not rater_id.strip():
            raise ValueError("A rater ID is required.")
        self.path, self.rater_id, self.queue_hash = Path(path), rater_id.strip(), queue_hash
        self.db = sqlite3.connect(str(self.path))
        self.db.executescript(_SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(revisions)")}
        for col, typ in (("spans_json", "TEXT"), ("noci_s", "REAL"), ("not_s", "REAL"), ("unsure_s", "REAL")):        # files made by older versions
            if col not in cols:
                self.db.execute(f"ALTER TABLE revisions ADD COLUMN {col} {typ}")
        row = self.db.execute("SELECT value FROM meta WHERE key='rater_id'").fetchone()
        if row and row[0] != self.rater_id:
            raise ValueError(f"This label file belongs to rater '{row[0]}', not '{self.rater_id}'.")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('rater_id', ?)", (self.rater_id,))
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def add(self, window_id: str, label: Optional[str] = None, *, time_spent_s: float = float("nan"), sweep_s: float = float("nan"),
            trend_span_s: float = float("nan"), viewed_frac: float = float("nan"), tracks_shown: str = "",
            panels_shown: str = "", research_mode: bool = False, spans=(), block_s: float = float("nan")) -> int:
        """`spans`: sections the rater marked, [(start_s, end_s, kind), ...] in case time (kind: nociceptive |
        not_nociceptive). Unmarked time is 'not sure'. If `label` is omitted it is derived from the sections."""
        spans = [(float(a), float(b), k) for a, b, k in spans]
        if any(k not in SPAN_KINDS for _a, _b, k in spans):
            raise ValueError(f"span kind must be one of {SPAN_KINDS}")
        label = label or window_label(spans)
        noci_s, not_s, unsure_s = span_totals(spans, block_s)
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        rev = self.db.execute("SELECT COALESCE(MAX(revision),0)+1 FROM revisions WHERE window_id=? AND rater_id=?",
                              (window_id, self.rater_id)).fetchone()[0]
        self.db.execute(
            "INSERT INTO revisions(window_id,rater_id,label,revision,ts_utc,time_spent_s,sweep_s,trend_span_s,"
            "viewed_frac,tracks_shown,panels_shown,research_mode,viewer_version,queue_hash,spans_json,noci_s,not_s,unsure_s) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (window_id, self.rater_id, label, rev, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             _num(time_spent_s), _num(sweep_s), _num(trend_span_s), _num(viewed_frac), tracks_shown, panels_shown,
             int(research_mode), VIEWER_VERSION, self.queue_hash,
             json.dumps([[round(a, 2), round(b, 2), k] for a, b, k in spans]),
             _num(noci_s), _num(not_s), _num(unsure_s)))
        self.db.commit()
        return rev

    def current(self, window_id: str) -> Optional[str]:
        r = self.db.execute("SELECT label FROM revisions WHERE window_id=? AND rater_id=? ORDER BY revision DESC LIMIT 1",
                            (window_id, self.rater_id)).fetchone()
        return r[0] if r else None

    def current_spans(self, window_id: str) -> list:
        r = self.db.execute("SELECT spans_json FROM revisions WHERE window_id=? AND rater_id=? ORDER BY revision DESC LIMIT 1",
                            (window_id, self.rater_id)).fetchone()
        return [(float(x[0]), float(x[1]), x[2] if len(x) > 2 else "nociceptive")
                for x in json.loads(r[0])] if r and r[0] else []

    def final_labels(self) -> dict[str, str]:
        rows = self.db.execute(
            "SELECT window_id,label FROM revisions r WHERE rater_id=? AND revision="
            "(SELECT MAX(revision) FROM revisions WHERE window_id=r.window_id AND rater_id=r.rater_id)",
            (self.rater_id,)).fetchall()
        return dict(rows)

    def revisions_frame(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM revisions WHERE rater_id=? ORDER BY rev_id", self.db,
                                 params=(self.rater_id,))

    def final_frame(self) -> pd.DataFrame:
        rev = self.revisions_frame()
        if rev.empty:
            return rev
        return rev.sort_values("revision").groupby("window_id", as_index=False).last()


def window_order(queue: pd.DataFrame, rater_id: str, role: int = 1) -> list[str]:
    """Blinded, reproducible, rater-specific random order. Role 2 sees only windows with rater2 == True."""
    q = queue if role == 1 else queue[queue.rater2.astype(bool)]
    key = {w: R.hash_u(rater_id, w, "order") for w in q.window_id}
    return sorted(key, key=key.get)


def queue_hash(queue: pd.DataFrame) -> str:
    import hashlib
    return hashlib.sha256(pd.util.hash_pandas_object(queue[["window_id", "stratum"]], index=False).values.tobytes()
                          ).hexdigest()[:12]


def export_labels(store: LabelStore, queue: pd.DataFrame, out_dir) -> dict:
    """labels_final.csv (one row per window: label, binary target, queue columns, sampling probability) and
    revisions.csv (full history). `label_binary`: 1/0, empty for cannot_tell."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fin = store.final_frame()
    q = queue.copy()
    if fin.empty:
        merged = pd.DataFrame(columns=list(q.columns) + ["rater_id", "label", "label_binary"])
    else:
        merged = q.merge(fin.drop(columns=["rev_id"]), on="window_id", how="inner")
        merged["label_binary"] = merged.label.map(BINARY)
    p1, p2 = out / f"labels_final_{store.rater_id}.csv", out / f"revisions_{store.rater_id}.csv"
    p3 = out / f"marked_sections_{store.rater_id}.csv"
    merged.to_csv(p1, index=False)
    store.revisions_frame().to_csv(p2, index=False)
    marks, secs = [], []
    for _, r in merged.iterrows():                                   # final revision of each window
        bs = float(r.get("block_start_s", 0.0))
        be = float(r.get("block_end_s", bs))
        spans = [(float(x[0]), float(x[1]), x[2] if len(x) > 2 else "nociceptive")
                 for x in (json.loads(r["spans_json"]) if isinstance(r.get("spans_json"), str) and r["spans_json"] else [])]
        for a, b, k in spans:
            marks.append({"window_id": r.window_id, "case_id": r.get("case_id"), "rater_id": store.rater_id, "kind": k,
                          "start_s": a, "end_s": b, "duration_s": b - a, "start_in_window_s": a - bs, "end_in_window_s": b - bs})
        for t in np.arange(bs, be, 1.0):                             # 1 Hz target: 1 likely, 0 unlikely, empty = not sure
            v = next((1 if k == "nociceptive" else 0 for a, b, k in spans if a <= t + 0.5 <= b), None)
            secs.append({"window_id": r.window_id, "case_id": r.get("case_id"), "t_s": t, "t_in_window_s": t - bs, "target": v})
    pd.DataFrame(marks, columns=["window_id", "case_id", "rater_id", "kind", "start_s", "end_s", "duration_s",
                                 "start_in_window_s", "end_in_window_s"]).to_csv(p3, index=False)
    p4 = out / f"second_labels_{store.rater_id}.csv"
    pd.DataFrame(secs, columns=["window_id", "case_id", "t_s", "t_in_window_s", "target"]).to_csv(p4, index=False)
    return {"labels": p1, "revisions": p2, "marked_sections": p3, "second_labels": p4, "n_labelled": len(merged)}


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Cohen's kappa between two final-label frames on shared windows: 3-class and binary (cannot_tell excluded)."""
    m = a[["window_id", "label"]].merge(b[["window_id", "label"]], on="window_id", suffixes=("_a", "_b"))

    def kappa(x, y):
        cats = sorted(set(x) | set(y))
        if len(x) == 0:
            return float("nan")
        po = float(np.mean(np.asarray(x) == np.asarray(y)))
        pe = sum(float(np.mean(np.asarray(x) == c)) * float(np.mean(np.asarray(y) == c)) for c in cats)
        return float("nan") if pe == 1 else (po - pe) / (1 - pe)

    bin_m = m[(m.label_a != "cannot_tell") & (m.label_b != "cannot_tell")]
    return {"n_shared": len(m), "kappa_3class": kappa(m.label_a, m.label_b),
            "n_binary": len(bin_m), "kappa_binary": kappa(bin_m.label_a, bin_m.label_b)}
