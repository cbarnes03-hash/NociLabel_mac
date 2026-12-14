"""Screening: open case -> eligibility -> maintenance bounds -> candidate blocks; many cases -> queue.

Runs on the researcher's machine (needs VitalDB access); the supervisor only sees the resulting queue.

Case-level criteria use only signals/metadata, never labels, rule outputs or model scores. Assign the
discovery/locked split on the FULL case list first (split_map), then screen, so an exclusion can never
move a case between splits. Every case gets one row in the case log with the FIRST failing reason.

Numbers marked [PLACEHOLDER] need supervisor sign-off.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .. import knowledge as kn
from ..data_access import CancelToken, CaseStore, DataAccessError, fetch_case_header
from ..doses import scan_case
from . import rules as R

NUMERIC_TRACKS = {                    # rules column -> candidate VitalDB track names (first present wins)
    "hr": ["Solar8000/HR"], "map": ["Solar8000/ART_MBP"], "sbp": ["Solar8000/ART_SBP"],
    "dbp": ["Solar8000/ART_DBP"], "etco2": ["Solar8000/ETCO2", "Primus/ETCO2"],
    "bis": ["BIS/BIS"], "sr": ["BIS/SR"], "bis_sqi": ["BIS/SQI"], "bt": ["Solar8000/BT"],
}
# required for the case pool: (reason code, any-of track names)
# First-pass track requirements (the order is the funnel order). Everything else the window rules need (HR/MAP numerics,
# BIS ...) is checked later, per case, on the cases that remain.
TCI_TRACKS = ["Orchestra/PPF20_CE", "Orchestra/RFTN20_CE", "Orchestra/RFTN50_CE"]   # either drug's effect-site track qualifies
REQUIRED_ANY = [
    ("no_ecg_waveform", ["SNUADC/ECG_II", "SNUADC/ECG_V5"]),
    ("no_abp_waveform", ["SNUADC/ART"]),
    ("no_eeg_waveform", ["BIS/EEG1_WAV", "BIS/EEG2_WAV"]),
    ("no_co2_waveform", ["Primus/CO2"]),
    ("no_tci", TCI_TRACKS),                              # propofol OR remifentanil TCI recorded: the TIVA marker (volatile use is checked later)
]
THORACIC_CARDIAC_RX = re.compile(r"thorac|cardi|coronary|cabg|valve|bypass|lobectomy|pneumonectomy|lung|mediastin|"
                                 r"esophag|oesophag|heart", re.I)
ETCO2_TRACKS = ["Solar8000/ETCO2", "Primus/ETCO2"]
CO2_WAVE_TRACKS = ["Primus/CO2"]
VOLATILE_RX = re.compile(r"(?:^|/)(?:INSP|EXP|FI|FE)_?(?:SEVO|DES|ISO|N2O)$", re.I)
VASOACTIVE_WORDS = ("ephedrine", "phenylephrine", "epinephrine", "adrenaline", "norepinephrine", "noradrenaline",
                    "atropine", "glycopyrr", "vasopressin", "dopamine", "dobutamine", "calcium", "metaraminol")
CONTEXT_COLS = ["age", "sex", "asa", "emop", "preop_htn", "preop_dm", "preop_arrhythmia", "department", "optype"]


@dataclass(frozen=True)
class ScreenConfig:
    min_age: float = 0.0             # all ages
    ce_on: float = 1.0               # propofol Ce (ug/mL) counted as "on"            [PLACEHOLDER]
    induction_len_s: float = 300.0   # induction end = first Ce>=ce_on + this          [PLACEHOLDER]
    emergence_frac: float = 0.7      # emergence = last time Ce >= frac * median Ce    [PLACEHOLDER]
    volatile_on: float = 0.2         # % inspired/expired agent counted as present     [PLACEHOLDER]
    volatile_max_s: float = 300.0    # more than this anywhere in the case -> not TIVA      [PLACEHOLDER]
    vaso_rate_change: float = 0.25   # vasoactive infusion rate step that is masked    [PLACEHOLDER]
    mask_len_s: float = 60.0
    min_blocks: int = 6              # fewer usable blocks -> case leaves the pool     [PLACEHOLDER]
    require_etco2: bool = True       # cases without an end-tidal CO2 numeric leave the pool
    require_co2_wave: bool = True    # cases without the capnogram waveform leave the pool (first-pass CO2 requirement)
    general_only: bool = True        # drop spinal/epidural/sedation cases (catalogue ane_type != General)
    exclude_thoracic_cardiac: bool = True   # bypass / one-lung ventilation can distort the signals
    rules: R.Config = field(default_factory=R.Config)


# --------------------------------------------------------------------------- eligibility
def required_any(cfg: ScreenConfig = ScreenConfig()) -> list:
    """Track requirements in the order they are checked (reason code, any-of track names)."""
    out = [(r, t) for r, t in REQUIRED_ANY if cfg.require_co2_wave or r != "no_co2_waveform"]
    if cfg.require_etco2:
        out.append(("no_etco2", ETCO2_TRACKS))
    return out


def clinical_reason(clinical: dict, cfg: ScreenConfig = ScreenConfig()) -> str:
    """First failing catalogue-level criterion (age, anaesthesia type), or ''."""
    age = clinical.get("age")
    if age is not None and pd.notna(age) and float(age) < cfg.min_age:
        return "age_under_min"
    if cfg.general_only:
        t = clinical.get("ane_type")
        if t is not None and pd.notna(t) and str(t).strip().lower() != "general":
            return "non_general_anaesthesia"
    if cfg.exclude_thoracic_cardiac:
        if any(clinical.get(k) is not None and pd.notna(clinical.get(k)) and THORACIC_CARDIAC_RX.search(str(clinical[k]))
               for k in ("department", "optype", "opname")):
            return "thoracic_or_cardiac"
    return ""


def check_eligibility(header, clinical: dict, cfg: ScreenConfig = ScreenConfig()) -> str:
    """First failing header-level criterion, or '' if the case passes."""
    why = clinical_reason(clinical, cfg)
    if why:
        return why
    names = set(header.tracks)
    for reason, any_of in required_any(cfg):
        if not names.intersection(any_of):
            return reason
    return ""


def case_context(clinical: dict) -> dict:
    """Case context columns copied to every block. beta_blocker is not in VitalDB (stays False)."""
    out = {}
    for k in CONTEXT_COLS:
        v = clinical.get(k)
        out[k] = None if v is None or (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)
    out["beta_blocker"] = bool(clinical.get("beta_blocker", False))
    return out


# --------------------------------------------------------------------------- maintenance bounds
def maintenance_bounds(t: np.ndarray, ce: np.ndarray, cfg: ScreenConfig = ScreenConfig(),
                       ane_start: Optional[float] = None, ane_end: Optional[float] = None):
    """(induction_end_s, emergence_start_s) from the propofol effect-site track, or None.

    induction_end = first time Ce >= ce_on  + induction_len_s
    emergence     = last time Ce >= emergence_frac * (median Ce after induction)
    Both clipped to the recorded anaesthetic period when the catalogue gives it."""
    ok = np.isfinite(t) & np.isfinite(ce)
    t, ce = t[ok], ce[ok]
    if ane_start is not None and np.isfinite(ane_start):
        keep = t >= ane_start
        t, ce = t[keep], ce[keep]
    if ane_end is not None and np.isfinite(ane_end):
        keep = t <= ane_end
        t, ce = t[keep], ce[keep]
    on = ce >= cfg.ce_on
    if not on.any():
        return None
    ind_end = float(t[on][0]) + cfg.induction_len_s
    after = t >= ind_end
    if after.sum() < 10:
        return None
    level = float(np.median(ce[after]))
    if level < cfg.ce_on:
        return None
    em = t[after & (ce >= cfg.emergence_frac * level)]
    if len(em) == 0 or em[-1] <= ind_end:
        return None
    return ind_end, float(em[-1])


# --------------------------------------------------------------------------- masks
def vasoactive_masks(store: CaseStore, raws: dict, cfg: ScreenConfig = ScreenConfig(),
                     dose_events=None) -> list[tuple[float, float, str]]:
    """Known confounders that raise HR/BP without nociception: vasoactive boluses (recorded text, derived
    candidates) and vasoactive infusion starts/steps. Opioid and hypnotic changes are deliberately NOT masked:
    they are the anaesthetist's response to nociception and would remove exactly the windows of interest."""
    out: list[tuple[float, float, str]] = []
    for ev in dose_events or []:
        low = (ev.label or "").lower()
        if ev.source.startswith("Recorded") and any(w in low for w in VASOACTIVE_WORDS):
            out.append((ev.time_s, ev.time_s + cfg.mask_len_s, "vasoactive bolus (recorded)"))
        elif not ev.source.startswith("Recorded") and ev.track:
            o = kn.parse_orchestra(ev.track)
            if o and o.drug_class == "VA":
                out.append((ev.time_s, ev.time_s + cfg.mask_len_s, f"vasoactive candidate ({o.drug})"))
    for name, raw in raws.items():
        o = kn.parse_orchestra(name)
        if not (o and o.drug_class == "VA" and o.kind == "RATE") or raw.t is None or len(raw.t) < 3:
            continue
        v = np.nan_to_num(np.asarray(raw.v, float))
        pos = v[v > 0]
        scale = float(np.median(pos)) if len(pos) else 0.0
        if scale <= 0:
            continue
        dv = np.abs(np.diff(v)) / scale
        for i in np.nonzero(dv >= cfg.vaso_rate_change)[0]:
            out.append((float(raw.t[i + 1]), float(raw.t[i + 1]) + cfg.mask_len_s, f"vasoactive infusion step ({o.drug})"))
    return sorted(out)


def volatile_seconds(raws: dict, t0: float, t1: float, cfg: ScreenConfig = ScreenConfig()) -> float:
    worst = 0.0
    for name, raw in raws.items():
        if not VOLATILE_RX.search(name) or raw.t is None or len(raw.t) < 2:
            continue
        m = (raw.t >= t0) & (raw.t <= t1)
        t, v = raw.t[m], np.asarray(raw.v, float)[m]
        if len(t) < 2:
            continue
        step = np.minimum(np.diff(t, append=t[-1]), 30.0)
        worst = max(worst, float(step[np.nan_to_num(v) >= cfg.volatile_on].sum()))
    return worst


# --------------------------------------------------------------------------- one case
def numeric_frame(raws: dict, header, dt: float) -> pd.DataFrame:
    cols = {}
    for col, cands in NUMERIC_TRACKS.items():
        for n in cands:
            if n in raws and raws[n].t is not None and len(raws[n].t):
                idx = np.rint(raws[n].t / dt).astype(int)
                cols[col] = pd.Series(np.asarray(raws[n].v, float), index=idx).groupby(level=0).mean()
                break
    if not cols:
        return pd.DataFrame()
    df = pd.concat(cols, axis=1)
    df = df.reindex(range(int(df.index.max()) + 1))
    df.index = df.index.to_numpy() * dt
    return df


@dataclass
class CaseResult:
    case_id: int
    reason: str                       # '' = in the pool
    blocks: pd.DataFrame = field(default_factory=pd.DataFrame)
    induction_end_s: Optional[float] = None
    emergence_start_s: Optional[float] = None

    def log_row(self) -> dict:
        ok = int((self.blocks.status == "ok").sum()) if len(self.blocks) else 0
        return {"case_id": self.case_id, "in_pool": self.reason == "", "reason": self.reason or "ok",
                "induction_end_s": self.induction_end_s, "emergence_start_s": self.emergence_start_s,
                "n_blocks": len(self.blocks), "n_blocks_ok": ok}


def screen_case(store: CaseStore, clinical: Optional[dict] = None, cfg: ScreenConfig = ScreenConfig(),
                cancel: Optional[CancelToken] = None, progress=None) -> CaseResult:
    clinical = clinical if clinical is not None else store.header.clinical
    cid = store.case_id
    why = check_eligibility(store.header, clinical, cfg)
    if why:
        return CaseResult(cid, why)
    names = set(store.header.tracks)
    num = [n for c in NUMERIC_TRACKS.values() for n in c if n in names]
    ppf = next((n for n in TCI_TRACKS if n in names), TCI_TRACKS[0])    # propofol if recorded, else remifentanil Ce
    volatile = [n for n in names if VOLATILE_RX.search(n)]
    va_rate = [n for n in names if (o := kn.parse_orchestra(n)) and o.drug_class == "VA" and o.kind == "RATE"]
    raws = store.ensure_tracks(list(dict.fromkeys(num + [ppf] + volatile + va_rate)), cancel, progress)
    ane = lambda k: (float(clinical[k]) if clinical.get(k) is not None and pd.notna(clinical.get(k)) else None)
    t_lo = ane("anestart") if ane("anestart") is not None else -np.inf
    t_hi = ane("aneend") if ane("aneend") is not None else np.inf
    if volatile_seconds(raws, t_lo, t_hi, cfg) > cfg.volatile_max_s:          # volatile agent anywhere in the case: not TIVA
        return CaseResult(cid, "not_tiva_volatile")
    b = maintenance_bounds(raws[ppf].t, np.asarray(raws[ppf].v, float), cfg, ane("anestart"), ane("aneend"))
    if b is None:
        return CaseResult(cid, "no_maintenance_phase")
    ind_end, em_start = b
    df = numeric_frame(raws, store.header, cfg.rules.dt_s)
    if df.empty or not {"hr", "map"} <= set(df.columns):
        return CaseResult(cid, "no_usable_numerics", induction_end_s=ind_end, emergence_start_s=em_start)
    dose = scan_case(store, cancel=cancel, progress=progress)
    masks = vasoactive_masks(store, raws, cfg, dose)
    events = {}
    if ane("opstart") is not None:
        events["opstart"] = ane("opstart")
    ctx = case_context(clinical)
    _steps, blocks = R.evaluate_case(cid, df, ind_end, em_start, cfg.rules, ctx=ctx, events=events, masks=masks)
    if blocks.empty:
        return CaseResult(cid, "no_blocks", induction_end_s=ind_end, emergence_start_s=em_start)
    res = CaseResult(cid, "", blocks, ind_end, em_start)
    if (blocks.status == "ok").sum() < cfg.min_blocks:
        res.reason = "too_few_blocks"
    return res


# --------------------------------------------------------------------------- many cases
def screen_cases(case_ids, split_map: dict, catalogue: pd.DataFrame, cfg: ScreenConfig = ScreenConfig(),
                 progress: Optional[Callable[[str], None]] = None, cancel: Optional[CancelToken] = None,
                 on_error: str = "log", cache_dir=None):
    """Returns (frame, case_log). `split_map` {case_id: 'discovery'|'locked'} must cover every case in
    case_ids (it is assigned on the FULL list before any exclusion).

    `cache_dir`: each finished case is saved there, so an interrupted run resumes where it stopped (delete the
    folder, or change any threshold, to start fresh: the cache is keyed by a hash of the screening settings)."""
    import hashlib
    import pickle
    cdir = None
    if cache_dir is not None:
        key = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()[:10]
        cdir = Path(cache_dir) / f"screen_{key}"
        cdir.mkdir(parents=True, exist_ok=True)
    cat = catalogue.set_index("caseid") if "caseid" in catalogue.columns else catalogue
    frames, log = [], []
    for i, cid in enumerate(case_ids, 1):
        if cancel:
            cancel.check()
        if progress:
            progress(f"Screening case {cid} ({i}/{len(case_ids)})...")
        clinical = cat.loc[cid].to_dict() if cid in cat.index else {}
        cp = cdir / f"case_{int(cid)}.pkl" if cdir else None
        res = None
        if cp is not None and cp.exists():
            try:
                res = pickle.loads(cp.read_bytes())
            except Exception:
                res = None
        if res is None:
            try:
                store = CaseStore(fetch_case_header(cid, clinical=clinical))
                res = screen_case(store, clinical, cfg, cancel, progress)
            except DataAccessError as exc:
                if on_error == "raise":
                    raise
                res = CaseResult(cid, f"data_error: {exc}"[:120])
            if cp is not None and not (res.reason.startswith("data_error")):
                cp.write_bytes(pickle.dumps(res))
        row = res.log_row()
        row["split"] = split_map[cid]
        log.append(row)
        if res.reason == "" and len(res.blocks):
            blk = res.blocks.copy()
            blk["split"] = split_map[cid]
            frames.append(blk)
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return frame, pd.DataFrame(log)


# --------------------------------------------------------------------------- queue
def build_queue(frame: pd.DataFrame, quotas_by_split: Optional[dict] = None, shared_frac: float = 0.2,
                salt: str = R.SAMPLER_SALT, min_outside_frac: float = 0.30) -> pd.DataFrame:
    """Hash-select windows per split and stratum; add the second-rater assignment.

    Default samples DISCOVERY only. Add a 'locked' entry deliberately when you are ready to label the test set.
    Second rater: every locked window plus a hash-chosen `shared_frac` of the others."""
    quotas_by_split = quotas_by_split or {"discovery": R.DEFAULT_QUOTAS}
    parts = []
    for split, quotas in quotas_by_split.items():
        sub = frame[frame.split == split]
        if sub.empty:
            continue
        sel = R.select_windows(sub, quotas, salt, min_outside_frac)
        parts.append(sel[sel.selected])
    if not parts:
        return pd.DataFrame()
    q = pd.concat(parts, ignore_index=True)
    u2 = [R.hash_u(c, s, salt + "-r2") for c, s in zip(q.case_id, q.block_start_s)]
    q["rater2"] = (q.split == "locked") | (np.asarray(u2) < shared_frac)
    q["window_id"] = q.case_id.astype(str) + "_" + q.block_start_s.astype(int).astype(str)
    keep_first = ["window_id", "case_id", "split", "block_start_s", "block_end_s", "stratum", "inclusion_prob",
                  "N_stratum", "rater2"]
    return q[keep_first + [c for c in q.columns if c not in keep_first and c not in
                           ("u", "rank_in_stratum", "n_quota", "selected")]].reset_index(drop=True)


def write_queue(queue: pd.DataFrame, out_dir, rules_cfg: R.Config, quotas_by_split=None, extra: Optional[dict] = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue.to_csv(out / "queue.csv", index=False)
    meta = {"rule_version": R.RULE_VERSION, "rule_hash": R.rule_hash(rules_cfg), "sampler_salt": R.SAMPLER_SALT,
            "quotas_by_split": quotas_by_split or {"discovery": R.DEFAULT_QUOTAS}, "n_windows": int(len(queue)),
            "by_stratum": queue.stratum.value_counts().to_dict() if len(queue) else {}, **(extra or {})}
    (out / "queue_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out / "queue.csv"
