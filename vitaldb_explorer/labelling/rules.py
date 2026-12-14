"""
Window-selection logic for the nociception window viewer (DRAFT 0.1).

Turns the supervisor's flowchart into code that, for one case, produces
candidate windows ("blocks") with a stratum label, using 15-minute LOCAL MEANS
as the reference for every change.

Pipeline
--------
1. Clean/resample numeric trends onto a regular grid (dt_s), mask implausible
   or low-quality samples.
2. Every `eval_step_s` inside the maintenance phase, compare the CURRENT mean
   (last `cur_s`) with the LOCAL reference mean (`ref_s` = 15 min, ending
   `guard_s` before the current window so the response does not contaminate its
   own baseline). Reference never reaches back before induction_end + settle_s.
3. Per step: evidence flags (HR up, MAP up ...), "against" flags (alternative
   explanations), the rule (STRONG / NEAR) and an independent detector.
4. Tile maintenance into non-overlapping blocks of `block_s`; each block gets
   exactly one stratum by precedence
       rule_positive > near_miss > detector > quiet
   so the strata PARTITION the sampling frame (needed for valid inclusion
   probabilities).
5. `select_windows` draws a fixed number per stratum by hash rank and records
   the inclusion probability (n_stratum / N_stratum).

Causality: every quantity at eval time t uses samples <= t only
(tested in test_window_rules.py).

Numbers marked [SUP] come from the supervisor's notes, [TABLE] from the
physiology table, [PLACEHOLDER] are mine and need supervisor sign-off.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

RULE_VERSION = "draft-0.1"
SAMPLER_SALT = "w1"  # deliberately different from the case-split SPLIT_SALT ("v1")
STRATA = ("rule_positive", "near_miss", "detector", "quiet")
BANDS = ("alpha", "beta", "delta", "gamma")

# Plausibility ranges [PLACEHOLDER]
RANGES = {
    "hr": (20, 220), "map": (20, 200), "sbp": (40, 300), "dbp": (10, 200),
    "pp": (10, 200), "etco2": (5, 80), "bis": (0, 100), "sr": (0, 100),
    "bt": (30, 42),
}


@dataclass(frozen=True)
class Config:
    # --- grid and time scales -------------------------------------------
    dt_s: float = 2.0            # grid spacing (VitalDB Solar8000 numerics are 2 s)
    ffill_s: float = 10.0        # bridge short gaps (e.g. 7 s Primus EtCO2)
    cur_s: int = 60              # "current" mean window                [PLACEHOLDER]
    guard_s: int = 120           # gap between reference and current    [PLACEHOLDER]
    ref_s: int = 900             # 15-minute local mean                 [requested]
    settle_s: int = 300          # post-induction settling before reference [SUP: 5-10 min]
    min_ref_valid_s: int = 300   # valid seconds needed in the reference [PLACEHOLDER]
    min_cur_cov: float = 0.5     # fraction of current window valid     [PLACEHOLDER]
    eval_step_s: int = 10
    block_s: int = 300           # unit shown to the supervisor         [PLACEHOLDER]
    min_block_eval_frac: float = 0.5
    # --- thresholds ------------------------------------------------------
    hr_rel: float = 0.10         # [SUP] HR change >10%
    map_rel: float = 0.10        # [SUP] MAP change >10%
    near_frac: float = 0.5       # near-miss = >=50% of threshold       [PLACEHOLDER]
    map_hypotension: float = 65.0   # [SUP]
    bis_lo: float = 40.0         # [SUP] aim BIS 40-60
    bis_hi: float = 60.0         # [SUP]
    bis_rise_rel: float = 0.10   # [PLACEHOLDER]
    sr_max: float = 0.0          # [SUP] aim SR = 0
    pp_fall_rel: float = 0.10    # [TABLE] pain = PP up or unchanged; falling = against [PLACEHOLDER size]
    etco2_fall_rel: float = 0.10 # [TABLE] sudden fall = against        [PLACEHOLDER size]
    etco2_marked_rel: float = 0.20  # [TABLE] marked rise = other cause [PLACEHOLDER size]
    eeg_rel: float = 0.20        # relative band-power change           [PLACEHOLDER]
    bis_sqi_min: float = 50.0    # [PLACEHOLDER]
    # tags only (not used for strata) [SUP]
    hr_tachy: float = 100.0
    hr_brady: float = 60.0
    pp_lo: float = 40.0
    pp_hi: float = 60.0
    temp_lo: float = 36.5
    temp_hi: float = 37.5
    # --- independent detector (different window, statistic, units) -------
    det_ref_s: int = 1800        # 30-min trailing, robust median/MAD   [PLACEHOLDER]
    det_z: float = 3.0           # [PLACEHOLDER]
    det_min_k: int = 10          # min 1-min means in the detector reference
    det_floor_rel: float = 0.02  # sd floor as fraction of median
    det_signals: tuple = ("hr", "map", "pp", "etco2", "bis") + BANDS
    # --- masks / frame ----------------------------------------------------
    confound_lookback_s: int = 300
    # An episode that straddles a block boundary shows up in two consecutive blocks.
    # False: keep both (flagged in `continues_prev`). True: leave the second out of the frame.
    drop_continuation: bool = False


def rule_hash(cfg: Config) -> str:
    payload = json.dumps({"v": RULE_VERSION, **asdict(cfg)}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# signal preparation
# ---------------------------------------------------------------------------
def _to_grid(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    idx = np.rint(df.index.values.astype(float) / cfg.dt_s).astype(int)
    g = df.groupby(idx).mean()
    g = g.reindex(range(int(g.index.max()) + 1))
    return g.ffill(limit=max(1, int(cfg.ffill_s / cfg.dt_s)))


def _clean(g: pd.DataFrame, cfg: Config) -> dict[str, np.ndarray]:
    sig = {k: g[k].where(g[k].between(*RANGES[k])) for k in
           ("hr", "map", "sbp", "dbp", "etco2", "bis", "sr", "bt") if k in g}
    if "sbp" in sig and "dbp" in sig:
        pp = sig["sbp"] - sig["dbp"]
        sig["pp"] = pp.where(pp.between(*RANGES["pp"]))
        if "map" in sig:  # dbp <= map <= sbp, else damped/flushed line
            sig["map"] = sig["map"].mask((sig["map"] > sig["sbp"]) | (sig["map"] < sig["dbp"]))
    if "bis_sqi" in g:
        bad = g["bis_sqi"] < cfg.bis_sqi_min
        for k in ("bis", "sr"):
            if k in sig:
                sig[k] = sig[k].mask(bad)
    for b in BANDS:
        if b in g:
            sig[b] = g[b]
    sig.pop("sbp", None)
    sig.pop("dbp", None)
    return {k: v.to_numpy(float) for k, v in sig.items()}


class _Cum:
    """O(1) windowed mean/count over [a, b) using cumulative sums."""

    def __init__(self, x: np.ndarray):
        v = np.isfinite(x)
        self.n_total = len(x)
        self.s = np.r_[0.0, np.cumsum(np.where(v, x, 0.0))]
        self.c = np.r_[0, np.cumsum(v)]

    def mean_cnt(self, a, b):
        a = np.clip(a, 0, self.n_total)
        b = np.maximum(np.clip(b, 0, self.n_total), a)
        cnt = self.c[b] - self.c[a]
        m = np.where(cnt > 0, (self.s[b] - self.s[a]) / np.maximum(cnt, 1), np.nan)
        return m, cnt


def eeg_band_powers(eeg: np.ndarray, fs: float, epoch_s: int = 10, seg_s: int = 4,
                    t0_s: float = 0.0) -> pd.DataFrame:
    """Relative band power per epoch, indexed by epoch END time (causal).
    Bands [TABLE]: delta 0.5-4, alpha 8-13, beta 13-30, gamma 30-45 Hz; relative to 0.5-45 Hz.
    Flat or non-finite epochs -> NaN."""
    from scipy.signal import welch
    n = int(epoch_s * fs)
    rows, times = [], []
    for k in range(len(eeg) // n):
        x = np.asarray(eeg[k * n:(k + 1) * n], float)
        times.append(t0_s + (k + 1) * epoch_s)
        if not np.isfinite(x).all() or np.ptp(x) < 1e-9:
            rows.append([np.nan] * 4)
            continue
        f, p = welch(x - x.mean(), fs=fs, nperseg=int(seg_s * fs))
        tot = p[(f >= 0.5) & (f < 45)].sum()
        band = lambda lo, hi: p[(f >= lo) & (f < hi)].sum() / tot
        rows.append([band(8, 13), band(13, 30), band(0.5, 4), band(30, 45)])
    return pd.DataFrame(rows, index=times, columns=list(BANDS))


# ---------------------------------------------------------------------------
# core: one case -> steps, blocks
# ---------------------------------------------------------------------------
def evaluate_case(case_id, df: pd.DataFrame, induction_end_s: float, emergence_start_s: float,
                  cfg: Config = Config(), ctx: dict | None = None,
                  events: dict | None = None, masks: list | None = None):
    """
    df     : numeric trends indexed by seconds from case start. Columns (any may be
             missing): hr, map, sbp, dbp, etco2, bis, sr, bt, bis_sqi, alpha, beta,
             delta, gamma.  Invasive MAP is expected.
    ctx    : case context. Used keys: beta_blocker (bool, waives the HR criterion);
             everything else (age, emop, preop_htn, preop_dm, ...) is copied to output.
    events : {name: time_s} e.g. {"opstart": ...}; TAG ONLY, never used for strata.
    masks  : [(start_s, end_s, reason)] known confounders (e.g. vasopressor infusion
             changes); overlapping blocks leave the frame with status "masked:<reason>".
    Returns (steps_df, blocks_df).
    """
    ctx, events, masks = ctx or {}, events or {}, masks or []
    dt = cfg.dt_s
    g = _to_grid(df, cfg)
    sig = _clean(g, cfg)
    n_samp = len(g)
    cums = {k: _Cum(v) for k, v in sig.items()}

    n_cur, n_guard = int(round(cfg.cur_s / dt)), int(round(cfg.guard_s / dt))
    n_ref, n_step = int(round(cfg.ref_s / dt)), int(round(cfg.eval_step_s / dt))
    floor_idx = int(np.ceil((induction_end_s + cfg.settle_s) / dt))

    t_first = induction_end_s + cfg.settle_s + cfg.min_ref_valid_s + cfg.guard_s + cfg.cur_s
    t_last = min(emergence_start_s, (n_samp - 1) * dt)
    n_blocks = int((t_last - t_first) // cfg.block_s)
    empty = (pd.DataFrame(), pd.DataFrame())
    if n_blocks <= 0 or "hr" not in sig or "map" not in sig:
        return empty

    spb = cfg.block_s // cfg.eval_step_s
    k = np.arange(1, n_blocks * spb + 1)
    t_eval = t_first + cfg.eval_step_s * k
    block = (k - 1) // spb
    e = np.rint(t_eval / dt).astype(int)

    a_cur, b_cur = e + 1 - n_cur, e + 1
    b_ref = e + 1 - n_cur - n_guard
    a_ref = np.maximum(b_ref - n_ref, floor_idx)

    cur, ref, d = {}, {}, {}
    for name, cum in cums.items():
        cm, cc = cum.mean_cnt(a_cur, b_cur)
        rm, rc = cum.mean_cnt(a_ref, b_ref)
        cm = np.where(cc >= cfg.min_cur_cov * n_cur, cm, np.nan)
        rm = np.where(rc * dt >= cfg.min_ref_valid_s, rm, np.nan)
        cur[name], ref[name] = cm, rm
        with np.errstate(divide="ignore", invalid="ignore"):
            d[name] = np.where(rm > 0, (cm - rm) / rm, np.nan)

    def get(dct, name):
        return dct.get(name, np.full(len(e), np.nan))

    evaluable = np.isfinite(d["hr"]) & np.isfinite(d["map"])

    # ---- evidence ----------------------------------------------------------
    hr_up, map_up = d["hr"] >= cfg.hr_rel, d["map"] >= cfg.map_rel
    hr_half, map_half = d["hr"] >= cfg.near_frac * cfg.hr_rel, d["map"] >= cfg.near_frac * cfg.map_rel
    bis_up = (get(d, "bis") >= cfg.bis_rise_rel) | (get(cur, "bis") > cfg.bis_hi)
    et = get(d, "etco2")
    etco2_mild_up = (et >= 0) & (et < cfg.etco2_marked_rel)

    bands_present = [b for b in BANDS if b in sig]
    if bands_present:
        votes = ((get(d, "alpha") <= -cfg.eeg_rel).astype(int) + (get(d, "beta") >= cfg.eeg_rel)
                 + (get(d, "delta") <= -cfg.eeg_rel) + (get(d, "gamma") >= cfg.eeg_rel))
        eeg_arousal = votes >= 2
    else:
        eeg_arousal = np.zeros(len(e), bool)
    support = bis_up | eeg_arousal | etco2_mild_up

    # ---- alternative explanations ("against") ------------------------------
    a_hypot = get(cur, "map") < cfg.map_hypotension
    a_pp = get(d, "pp") <= -cfg.pp_fall_rel
    a_sr = get(cur, "sr") > cfg.sr_max
    a_bis_lo = get(cur, "bis") < cfg.bis_lo
    a_et_fall = et <= -cfg.etco2_fall_rel
    a_et_marked = et >= cfg.etco2_marked_rel
    against = a_hypot | a_pp | a_sr | a_bis_lo | a_et_fall | a_et_marked

    blunted = bool(ctx.get("beta_blocker", False))
    core = map_up & (hr_up | (blunted & support))
    strong = evaluable & core & ~against
    near = evaluable & ~strong & (map_up | hr_up | (map_half & hr_half))

    # ---- independent detector (30-min robust z, 1-min means) ---------------
    K = cfg.det_ref_s // cfg.cur_s
    kk = np.arange(K)
    zs = []
    for name in cfg.det_signals:
        if name not in cums:
            continue
        cum = cums[name]
        j_all = np.arange(cum.n_total)
        m60, c60 = cum.mean_cnt(j_all + 1 - n_cur, j_all + 1)
        m60 = np.where(c60 >= cfg.min_cur_cov * n_cur, m60, np.nan)
        j = e[:, None] - (n_cur + n_guard) - kk[None, :] * n_cur
        ok = (j - n_cur + 1 >= floor_idx) & (j >= 0)
        M = np.where(ok, m60[np.clip(j, 0, cum.n_total - 1)], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(M, axis=1)
            mad = np.nanmedian(np.abs(M - med[:, None]), axis=1)
        sd = np.maximum(np.maximum(1.4826 * mad, cfg.det_floor_rel * np.abs(med)), 1e-6)
        z = np.where(np.isfinite(M).sum(1) >= cfg.det_min_k, (cur[name] - med) / sd, np.nan)
        zs.append(z)
    if zs:
        Z = np.vstack(zs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            max_abs_z = np.nanmax(np.abs(Z), axis=0)
    else:
        max_abs_z = np.full(len(e), np.nan)
    det = evaluable & (max_abs_z >= cfg.det_z)

    steps = pd.DataFrame({
        "case_id": case_id, "t_s": t_eval, "block": block, "evaluable": evaluable,
        "cur_hr": cur["hr"], "ref_hr": ref["hr"], "d_hr": d["hr"],
        "cur_map": cur["map"], "ref_map": ref["map"], "d_map": d["map"],
        "cur_pp": get(cur, "pp"), "d_pp": get(d, "pp"),
        "cur_bis": get(cur, "bis"), "cur_sr": get(cur, "sr"),
        "cur_etco2": get(cur, "etco2"), "d_etco2": et, "cur_bt": get(cur, "bt"),
        "hr_up": hr_up, "map_up": map_up, "bis_up": bis_up, "eeg_arousal": eeg_arousal,
        "a_hypot": a_hypot, "a_pp": a_pp, "a_sr": a_sr, "a_bis_lo": a_bis_lo,
        "a_etco2_fall": a_et_fall, "a_etco2_marked": a_et_marked, "against": against,
        "strong": strong, "near": near, "max_abs_z": max_abs_z, "det": det,
    })
    steps["step_stratum"] = np.select([strong, near, det], ["rule_positive", "near_miss", "detector"],
                                      default="quiet")

    # ---- blocks -------------------------------------------------------------
    with np.errstate(invalid="ignore"):
        tag = pd.DataFrame({
            "block": block,
            "tachy": steps.cur_hr > cfg.hr_tachy, "brady": steps.cur_hr < cfg.hr_brady,
            "hypotension": steps.cur_map < cfg.map_hypotension,
            "pp_wide": steps.cur_pp > cfg.pp_hi, "pp_narrow": steps.cur_pp < cfg.pp_lo,
            "bis_out_of_range": (steps.cur_bis < cfg.bis_lo) | (steps.cur_bis > cfg.bis_hi),
            "sr_positive": steps.cur_sr > cfg.sr_max,
            "temp_high": steps.cur_bt > cfg.temp_hi, "temp_low": steps.cur_bt < cfg.temp_lo,
        })
    gb = steps.groupby("block")
    blocks = pd.DataFrame({
        "case_id": case_id,
        "block_start_s": t_first + cfg.block_s * np.arange(n_blocks),
    })
    blocks["block_end_s"] = blocks.block_start_s + cfg.block_s
    blocks["n_steps"] = gb.size().to_numpy()
    blocks["n_eval"] = gb["evaluable"].sum().to_numpy()
    for col in ("strong", "near", "det", "against"):
        blocks[f"{col}_any"] = gb[col].any().to_numpy()
    blocks["max_d_hr"], blocks["min_d_hr"] = gb["d_hr"].max().to_numpy(), gb["d_hr"].min().to_numpy()
    blocks["max_d_map"], blocks["min_d_map"] = gb["d_map"].max().to_numpy(), gb["d_map"].min().to_numpy()
    blocks["max_abs_z"] = gb["max_abs_z"].max().to_numpy()
    for col in tag.columns.drop("block"):
        blocks[f"tag_{col}"] = tag.groupby("block")[col].any().to_numpy()

    blocks["stratum"] = np.select(
        [blocks.strong_any, blocks.near_any, blocks.det_any],
        ["rule_positive", "near_miss", "detector"], default="quiet")

    # continuation: this block opens already flagged by the same run that closed the previous block
    first, last = gb["step_stratum"].first(), gb["step_stratum"].last()
    blocks["continues_prev"] = ((first.to_numpy() != "quiet") & (last.shift(1).to_numpy() != "quiet")
                                & (np.arange(n_blocks) > 0))

    status = np.where(blocks.n_eval < cfg.min_block_eval_frac * blocks.n_steps,
                      "dropped:coverage", "ok").astype(object)   # object: reason codes vary in length
    if cfg.drop_continuation:
        status[(status == "ok") & blocks.continues_prev.to_numpy()] = "dropped:continuation"
    for i, row in blocks.iterrows():
        if status[i] != "ok":
            continue
        for (ms, me, why) in masks:
            if ms <= row.block_end_s and me >= row.block_start_s - cfg.confound_lookback_s:
                status[i] = f"masked:{why}"
                break
    blocks["status"] = status

    ev_cols = {}
    for name, tm in events.items():
        ev_cols[f"event_{name}_within_5min"] = (
            (tm <= blocks.block_end_s) & (tm >= blocks.block_start_s - 300)).to_numpy()
    for kname, v in ev_cols.items():
        blocks[kname] = v
    for kname, v in ctx.items():
        blocks[f"ctx_{kname}"] = v
    blocks["rule_hash"] = rule_hash(cfg)
    blocks["rule_version"] = RULE_VERSION
    return steps, blocks


# ---------------------------------------------------------------------------
# selection with known inclusion probabilities
# ---------------------------------------------------------------------------
DEFAULT_QUOTAS = {"rule_positive": 300, "near_miss": 80, "detector": 60, "quiet": 60}  # [PLACEHOLDER]


def hash_u(case_id, block_start_s, salt: str = SAMPLER_SALT) -> float:
    h = hashlib.sha256(f"{salt}-{case_id}-{int(block_start_s)}".encode()).hexdigest()
    return int(h[:15], 16) / 16 ** 15


def select_windows(blocks: pd.DataFrame, quotas: dict = DEFAULT_QUOTAS, salt: str = SAMPLER_SALT,
                   min_outside_frac: float = 0.30) -> pd.DataFrame:
    """Fixed-size draw per stratum by hash rank (simple random sample without replacement
    within stratum), inclusion_prob = n/N. Pass ONLY blocks from the split you are sampling
    (discovery). Frame = status == "ok"."""
    ok = blocks[blocks.status == "ok"].copy()
    ok["u"] = [hash_u(c, s, salt) for c, s in zip(ok.case_id, ok.block_start_s)]
    ok["N_stratum"] = ok.groupby("stratum")["u"].transform("size")
    ok["rank_in_stratum"] = ok.groupby("stratum")["u"].rank(method="first")
    ok["n_quota"] = np.minimum(ok.stratum.map(quotas).fillna(0), ok.N_stratum)
    ok["inclusion_prob"] = ok.n_quota / ok.N_stratum
    ok["selected"] = ok.rank_in_stratum <= ok.n_quota
    sel = ok[ok.selected]
    if len(sel) and (sel.stratum != "rule_positive").mean() < min_outside_frac:
        warnings.warn(
            f"only {(sel.stratum != 'rule_positive').mean():.0%} of selected windows are outside "
            f"the rule (target >= {min_outside_frac:.0%}); raise the non-rule quotas")
    return ok


def frame_summary(blocks: pd.DataFrame) -> pd.DataFrame:
    """Counts for the TRIPOD+AI flow diagram: blocks by status and stratum."""
    return blocks.groupby(["status", "stratum"]).size().unstack(fill_value=0)
