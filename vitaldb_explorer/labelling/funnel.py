"""Case-flow helpers for the screening notebook: how many cases each criterion removes, by split.

Everything here is pure (arrays in, tables/figures out) so it can be tested offline. Plots use matplotlib, which is
only needed for the notebook (requirements-notebook.txt).
"""
from __future__ import annotations

import io
import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .. import config, data_access as da
from . import screening as S

SPLIT_COLOURS = {"discovery": "#2B7BB9", "locked": "#E08A1E"}
LATER_REASONS = ["not_tiva_volatile", "no_maintenance_phase", "no_usable_numerics", "no_blocks",
                 "too_few_blocks"]
REASON_TEXT = {
    "age_under_min": "age below minimum", "non_general_anaesthesia": "not general anaesthesia (spinal / sedation)",
    "no_invasive_map": "no invasive MAP", "no_invasive_sbp_dbp": "no invasive SBP/DBP", "no_hr": "no HR",
    "no_ecg_waveform": "no ECG waveform", "no_eeg_waveform": "no EEG waveform", "no_pleth_waveform": "no pleth waveform",
    "no_bis_numeric": "no BIS", "no_tci": "no propofol or remifentanil TCI", "no_tci_propofol": "no propofol TCI", "no_tci_remifentanil": "no remifentanil TCI",
    "no_etco2": "no EtCO2 numeric", "no_co2_waveform": "no CO2 waveform",
    "no_maintenance_phase": "no maintenance phase", "not_tiva_volatile": "volatile agent used (not TIVA)",
    "thoracic_or_cardiac": "thoracic / cardiac surgery", "no_abp_waveform": "no ABP waveform",
    "no_usable_numerics": "no usable numerics", "no_blocks": "no blocks", "too_few_blocks": "too few usable blocks",
}


def reason_order(cfg: S.ScreenConfig = S.ScreenConfig()) -> list[str]:
    """Reason codes in the order the screening applies them."""
    head = (["age_under_min"] if cfg.min_age > 0 else []) + (["non_general_anaesthesia"] if cfg.general_only else []) + \
           (["thoracic_or_cardiac"] if cfg.exclude_thoracic_cardiac else [])
    return head + [r for r, _ in S.required_any(cfg)] + LATER_REASONS


# ------------------------------------------------------------------ track availability (no per-case downloads)
def fetch_track_table(cache: bool = True, refresh: bool = False) -> pd.DataFrame:
    """VitalDB's table of which tracks exist in which case (caseid, tname). One small download, cached."""
    path = config.cache_dir() / "trks.csv"
    if cache and path.exists() and not refresh:
        return pd.read_csv(path)
    raw = da._http_get(config.TRKS_URL, timeout=120)
    df = pd.read_csv(io.BytesIO(raw))
    df = df.rename(columns={c: c.lower() for c in df.columns})
    if cache:
        try:
            df.to_csv(path, index=False)
        except OSError:
            pass
    return df


def names_by_case(track_table: pd.DataFrame) -> dict[int, set]:
    return {int(k): set(v) for k, v in track_table.groupby("caseid")["tname"]}


def header_reasons(case_ids: Iterable[int], names: dict, catalogue: pd.DataFrame,
                   cfg: S.ScreenConfig = S.ScreenConfig()) -> pd.Series:
    """First failing catalogue/track criterion per case ('' = passes all header-level criteria)."""
    cat = catalogue.set_index("caseid") if "caseid" in catalogue.columns else catalogue
    out = {}
    for cid in case_ids:
        clin = cat.loc[cid].to_dict() if cid in cat.index else {}
        why = S.clinical_reason(clin, cfg)
        if not why:
            have = names.get(int(cid), set())
            why = next((r for r, any_of in S.required_any(cfg) if not have.intersection(any_of)), "")
        out[int(cid)] = why
    return pd.Series(out, name="reason")


def marginal_missing(case_ids: Iterable[int], split_map: dict, names: dict, catalogue: pd.DataFrame,
                     cfg: S.ScreenConfig = S.ScreenConfig()) -> pd.DataFrame:
    """For each criterion on its own (ignoring order): how many cases fail it, by split."""
    cat = catalogue.set_index("caseid") if "caseid" in catalogue.columns else catalogue
    rows = []
    for cid in case_ids:
        clin = cat.loc[cid].to_dict() if cid in cat.index else {}
        fails = []
        c0 = S.clinical_reason(clin, cfg)
        if c0:
            fails.append(c0)
        have = names.get(int(cid), set())
        fails += [r for r, any_of in S.required_any(cfg) if not have.intersection(any_of)]
        rows += [{"reason": r, "split": split_map[cid]} for r in fails]
    if not rows:
        return pd.DataFrame(columns=["reason", "split", "n"])
    return pd.DataFrame(rows).groupby(["reason", "split"]).size().rename("n").reset_index()


def funnel_table(case_ids: Iterable[int], split_map: dict, reasons: pd.Series, order: list[str]) -> pd.DataFrame:
    """Sequential funnel: cases still in the pool after each criterion (first failing reason wins).
    Rows: step, split, excluded, remaining. The first row is 'all cases'. Unlisted reasons (e.g. data_error) are
    appended in order of first appearance so nothing is silently dropped."""
    ids = [int(c) for c in case_ids]
    extra = [r for r in dict.fromkeys(reasons.loc[ids].astype(str)) if r not in order and r not in ("", "ok")]
    steps = order + extra
    splits = sorted({split_map[c] for c in ids})
    rem = {s: sum(split_map[c] == s for c in ids) for s in splits}
    rows = [{"step": "all cases", "split": s, "excluded": 0, "remaining": rem[s]} for s in splits]
    r = reasons.loc[ids].astype(str).replace("ok", "")
    for step in steps:
        for s in splits:
            n = int(sum(1 for c in ids if split_map[c] == s and r.loc[c] == step))
            rem[s] -= n
            rows.append({"step": step, "split": s, "excluded": n, "remaining": rem[s]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return plt


def plot_split_sizes(split_map: dict, title: str = "Cases by split"):
    plt = _plt()
    ser = pd.Series(split_map).value_counts()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(ser.index, ser.values, color=[SPLIT_COLOURS.get(k, "grey") for k in ser.index])
    for i, v in enumerate(ser.values):
        ax.text(i, v, f"{v}\n({100 * v / ser.sum():.0f}%)", ha="center", va="bottom")
    ax.set_title(title)
    ax.set_ylabel("cases")
    ax.margins(y=0.2)
    fig.tight_layout()
    return fig


def plot_funnel(table: pd.DataFrame, title: str = "Cases remaining after each criterion"):
    """Left: cases remaining per split after each step. Right: cases removed by each step."""
    plt = _plt()
    steps = list(dict.fromkeys(table.step))
    splits = sorted(table.split.unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 0.42 * len(steps) + 1.8), sharey=True,
                               gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(steps))
    left = np.zeros(len(steps))
    for s in splits:
        v = np.array([table[(table.step == st) & (table.split == s)].remaining.iloc[0] for st in steps], float)
        a.barh(y, v, left=left, color=SPLIT_COLOURS.get(s, "grey"), label=s)
        left += v
    for i, tot in enumerate(left):
        a.text(tot, i, f" {int(tot)}", va="center")
    a.set_yticks(y, [REASON_TEXT.get(s, s) for s in steps])
    a.invert_yaxis()
    a.set_xlabel("cases remaining")
    a.set_title(title)
    a.legend(loc="lower right")
    left = np.zeros(len(steps))
    for s in splits:
        v = np.array([table[(table.step == st) & (table.split == s)].excluded.iloc[0] for st in steps], float)
        b.barh(y, v, left=left, color=SPLIT_COLOURS.get(s, "grey"))
        left += v
    for i, tot in enumerate(left):
        if tot:
            b.text(tot, i, f" -{int(tot)}", va="center")
    b.set_xlabel("cases removed by this step")
    b.set_title("Removed")
    fig.tight_layout()
    return fig


def plot_marginal(marg: pd.DataFrame, n_cases: int, title: str = "Cases failing each criterion on its own"):
    plt = _plt()
    if marg.empty:
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, "no case fails any criterion", ha="center")
        ax.axis("off")
        return fig
    piv = marg.pivot_table(index="reason", columns="split", values="n", fill_value=0)
    piv = piv.loc[piv.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(piv) + 1.5))
    left = np.zeros(len(piv))
    for s in piv.columns:
        ax.barh(range(len(piv)), piv[s].values, left=left, color=SPLIT_COLOURS.get(s, "grey"), label=s)
        left += piv[s].values
    for i, tot in enumerate(left):
        ax.text(tot, i, f" {int(tot)}  ({100 * tot / n_cases:.0f}%)", va="center")
    ax.set_yticks(range(len(piv)), [REASON_TEXT.get(r, r) for r in piv.index])
    ax.set_xlabel("cases")
    ax.set_title(title)
    ax.legend()
    ax.margins(x=0.25)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ regional anaesthesia / nerve blocks (exploratory)
REGIONAL_PATTERNS = [
    r"nerve block", r"\bblock\b", r"\btap\b", r"erector", r"\besp\b", r"\bpecs?\b", r"quadratus", r"\bql\b",
    r"femoral", r"sciatic", r"adductor", r"fascia iliaca", r"interscalene", r"supraclavicular", r"axillary",
    r"paravertebral", r"rectus sheath", r"ilioinguinal", r"caudal", r"epidural", r"spinal", r"intrathecal",
    r"infiltration", r"ropivacaine", r"bupivacaine", r"levobupivacaine", r"marcaine", r"naropin",
]


def scan_regional(events: list, patterns: list[str] = REGIONAL_PATTERNS, opstart_s: Optional[float] = None) -> dict:
    """events: [(time_s, track, text)]. Returns hit count, first hit (seconds relative to incision when known) and the
    distinct matching texts (for manual review)."""
    rx = re.compile("|".join(f"(?:{p})" for p in patterns), re.I)
    hits = [(float(t), str(txt)) for t, _trk, txt in events if rx.search(str(txt))]
    if not hits:
        return {"n_hits": 0, "first_hit_s": np.nan, "first_hit_rel_opstart_s": np.nan, "texts": ""}
    first = min(t for t, _ in hits)
    rel = first - opstart_s if opstart_s is not None and np.isfinite(opstart_s) else np.nan
    return {"n_hits": len(hits), "first_hit_s": first, "first_hit_rel_opstart_s": rel,
            "texts": " | ".join(dict.fromkeys(txt for _, txt in hits))[:300]}


def case_regional(cid: int, clinical: dict, opstart_s: Optional[float] = None) -> dict:
    """Scan one case's recorded event texts for regional-anaesthesia keywords. Event tracks are small and are already
    in the disk cache for cases that were screened to the dose-scan stage."""
    from .. import doses
    store = da.CaseStore(da.fetch_case_header(int(cid), clinical=clinical))
    text, _vol, _rate = doses.candidate_tracks(store)
    events = []
    if text:
        raws = store.ensure_tracks(text)
        for n in text:
            events += [(float(t), n, str(v)) for t, v in zip(raws[n].t, raws[n].v)]
    return scan_regional(events, opstart_s=opstart_s)


_NEURAXIAL = re.compile(r"epidural|spinal|intrathecal|caudal", re.I)
_PERIPH = re.compile(r"block|\btap\b|erector|\besp\b|\bpecs?\b|quadratus|\bql\b|femoral|sciatic|adductor|fascia|"
                     r"interscalene|supraclavicular|axillary|paravertebral|rectus sheath|ilioinguinal", re.I)


def regional_category(texts: str) -> str:
    """Coarse class of a case's matching event texts: neuraxial / peripheral block / local anaesthetic only / none."""
    if not texts:
        return "none"
    if _NEURAXIAL.search(texts):
        return "neuraxial"
    if _PERIPH.search(texts):
        return "peripheral block"
    return "local anaesthetic only"
