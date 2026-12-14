"""Tests for the window-selection rules on synthetic cases with known events."""
import numpy as np
import pandas as pd
import pytest

from vitaldb_explorer.labelling import rules as R

DT = 2.0
IND_END = 600.0          # induction ends at 10 min
MIN = 60.0


def make_case(seed=0, minutes=180, events=()):
    """2-s numeric trends. events: (kind, start_min, end_min)."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 / DT)
    t = np.arange(n) * DT

    def ar(sd, phi=0.98):
        x = np.zeros(n)
        e = rng.standard_normal(n) * sd * np.sqrt(1 - phi ** 2)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x

    hr = 70 + ar(1.5)
    mp = 80 + ar(2.0)
    pp = 40 + ar(1.0)
    etco2 = 35 + ar(0.4)
    bis = 50 + ar(1.5)
    sr = np.zeros(n)
    bt = np.full(n, 36.6)
    for kind, a, b in events:
        m = (t >= a * MIN) & (t < b * MIN)
        ramp = np.clip((t - a * MIN) / 30.0, 0, 1) * m          # 30 s ramp
        if kind == "pain":                                       # HR+20%, MAP+20%, PP up, BIS up, EtCO2 up
            hr += 14 * ramp; mp += 16 * ramp; pp += 4 * ramp; bis += 6 * ramp; etco2 += 1.5 * ramp
        elif kind == "hypovol":                                  # HR up, MAP down, PP down, EtCO2 down
            hr += 14 * ramp; mp -= 25 * ramp; pp -= 12 * ramp; etco2 -= 5 * ramp
        elif kind == "hr_only":
            hr += 11 * ramp
        elif kind == "pain_with_sr":                             # full haemodynamic pattern but suppression
            hr += 14 * ramp; mp += 16 * ramp; pp += 4 * ramp; sr[m] = 5.0
        elif kind == "map_only_bis":                             # HR flat, MAP up, BIS up (beta-blocked look)
            mp += 16 * ramp; bis += 8 * ramp
    sbp = mp + (pp * 0.6)
    dbp = sbp - pp
    df = pd.DataFrame({"hr": hr, "map": mp, "sbp": sbp, "dbp": dbp, "etco2": etco2,
                       "bis": bis, "sr": sr, "bt": bt}, index=t)
    return df


def blocks_for(df, **kw):
    steps, blocks = R.evaluate_case(1, df, IND_END, len(df) * DT - 120, **kw)
    return steps, blocks


def block_at(blocks, minute):
    """The block that contains the given minute."""
    s = minute * MIN
    row = blocks[(blocks.block_start_s <= s) & (blocks.block_end_s > s)]
    assert len(row) == 1
    return row.iloc[0]


EVENTS = [("pain", 60, 63), ("hypovol", 90, 96), ("hr_only", 120, 123), ("pain_with_sr", 150, 153)]


@pytest.fixture(scope="module")
def case():
    df = make_case(seed=1, events=EVENTS)
    return df, *blocks_for(df)


def test_block_grid_starts_after_warmup(case):
    _, _, blocks = case
    cfg = R.Config()
    first = IND_END + cfg.settle_s + cfg.min_ref_valid_s + cfg.guard_s + cfg.cur_s
    assert blocks.block_start_s.iloc[0] == first
    assert (np.diff(blocks.block_start_s) == cfg.block_s).all()


def test_pain_block_is_rule_positive(case):
    _, _, blocks = case
    assert block_at(blocks, 62).stratum == "rule_positive"


def test_hypovolaemia_is_not_rule_positive(case):
    _, _, blocks = case
    for m in (91, 94, 96):
        assert block_at(blocks, m).stratum != "rule_positive"


def test_hr_only_is_near_miss(case):
    _, _, blocks = case
    assert block_at(blocks, 122).stratum == "near_miss"


def test_full_pattern_with_suppression_is_near_miss_not_positive(case):
    _, _, blocks = case
    b = block_at(blocks, 152)
    assert b.stratum == "near_miss" and b.against_any


def test_continuation_is_marked_and_optionally_dropped(case):
    df, _, blocks = case
    assert not block_at(blocks, 60).continues_prev
    assert block_at(blocks, 65).continues_prev                 # tail of the 60-63 min episode
    _, b2 = blocks_for(df, cfg=R.Config(drop_continuation=True))
    assert block_at(b2, 65).status == "dropped:continuation"
    assert block_at(b2, 60).status == "ok"


def test_no_false_rule_positives_in_quiet_stretches():
    # noise only, several seeds
    for seed in range(5):
        _, blocks = blocks_for(make_case(seed=seed, events=[]))
        assert (blocks.stratum == "rule_positive").sum() == 0, seed
        assert (blocks.status == "ok").all()


def test_strata_partition_the_frame(case):
    _, _, blocks = case
    ok = blocks[blocks.status == "ok"]
    assert set(ok.stratum) <= set(R.STRATA)
    assert ok.stratum.notna().all()


def test_beta_blocker_waives_hr_when_supported():
    df = make_case(seed=2, events=[("map_only_bis", 60, 63)])
    _, b_plain = blocks_for(df)
    _, b_bb = blocks_for(df, ctx={"beta_blocker": True})
    assert block_at(b_plain, 62).stratum == "near_miss"
    assert block_at(b_bb, 62).stratum == "rule_positive"


def test_no_look_ahead():
    """Changing data after time T must not change any step at or before T."""
    df = make_case(seed=3, events=EVENTS)
    T = 100 * MIN
    steps_a, _ = blocks_for(df)
    df2 = df.copy()
    late = df2.index > T
    df2.loc[late, "hr"] = df2.loc[late, "hr"] * 1.8
    df2.loc[late, "map"] = df2.loc[late, "map"] * 0.6
    df2.loc[late, "bis"] = 5
    steps_b, _ = blocks_for(df2)
    a = steps_a[steps_a.t_s <= T].drop(columns="case_id").reset_index(drop=True)
    b = steps_b[steps_b.t_s <= T].drop(columns="case_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_induction_period_never_enters_reference():
    """A huge pre-induction HR must not affect the reference."""
    df = make_case(seed=4, events=[])
    df.loc[df.index < IND_END, "hr"] = 160
    steps, _ = blocks_for(df)
    assert steps.ref_hr.dropna().max() < 100


def test_coverage_drop():
    df = make_case(seed=5, events=[])
    cfg = R.Config()
    start = IND_END + cfg.settle_s + cfg.min_ref_valid_s + cfg.guard_s + cfg.cur_s
    bad = (df.index >= start + 2 * cfg.block_s) & (df.index < start + 3 * cfg.block_s + cfg.cur_s)
    df.loc[bad, "map"] = np.nan
    _, blocks = blocks_for(df)
    assert (blocks.status == "dropped:coverage").any()


def test_masking_removes_block_from_frame():
    df = make_case(seed=1, events=[("pain", 60, 63)])
    _, blocks = blocks_for(df, masks=[(61 * MIN, 61.5 * MIN, "bolus candidate")])
    assert block_at(blocks, 62).status == "masked:bolus candidate"
    sel = R.select_windows(blocks)
    assert not ((sel.block_start_s <= 62 * MIN) & (sel.block_end_s > 62 * MIN)).any()


def test_events_are_tags_only():
    df = make_case(seed=1, events=[("pain", 60, 63)])
    _, b1 = blocks_for(df, events={"opstart": 59 * MIN})
    _, b0 = blocks_for(df)
    assert (b1.stratum == b0.stratum).all()
    assert b1.filter(like="event_opstart").any().any()


def _frame(n_per_stratum):
    rows = []
    for s, n in n_per_stratum.items():
        for i in range(n):
            rows.append({"case_id": i % 40, "block_start_s": 1000 + 300 * i + hash(s) % 7 * 0, "stratum": s,
                         "status": "ok"})
    f = pd.DataFrame(rows)
    f["block_start_s"] = f.groupby("case_id").cumcount() * 300 + 1000 + f.stratum.map(
        {"rule_positive": 0, "near_miss": 100000, "detector": 200000, "quiet": 300000})
    return f


def test_selection_probabilities_and_determinism():
    frame = _frame({"rule_positive": 900, "near_miss": 500, "detector": 400, "quiet": 2000})
    a = R.select_windows(frame)
    b = R.select_windows(frame.sample(frac=1, random_state=0))
    key = ["case_id", "block_start_s"]
    sa = set(map(tuple, a[a.selected][key].values))
    sb = set(map(tuple, b[b.selected][key].values))
    assert sa == sb                                            # order-independent, reproducible
    for s, q in R.DEFAULT_QUOTAS.items():
        sub = a[a.stratum == s]
        assert sub.selected.sum() == q
        assert np.allclose(sub.inclusion_prob, q / len(sub))
        # Horvitz-Thompson: sum of 1/pi over selected == stratum size
        assert np.isclose((1 / sub[sub.selected].inclusion_prob).sum(), len(sub))
    c = R.select_windows(frame, salt="other")
    assert set(map(tuple, c[c.selected][key].values)) != sa     # salt changes the draw


def test_quota_larger_than_supply_takes_all():
    frame = _frame({"rule_positive": 900, "near_miss": 20, "detector": 400, "quiet": 2000})
    out = R.select_windows(frame)
    nm = out[out.stratum == "near_miss"]
    assert nm.selected.all() and (nm.inclusion_prob == 1.0).all()


def test_outside_fraction_warning():
    frame = _frame({"rule_positive": 900, "near_miss": 5, "detector": 5, "quiet": 5})
    with pytest.warns(UserWarning, match="outside"):
        R.select_windows(frame)


def test_sampler_salt_differs_from_split_salt():
    assert R.SAMPLER_SALT != "v1"


def test_rule_hash_changes_with_config():
    assert R.rule_hash(R.Config()) != R.rule_hash(R.Config(hr_rel=0.15))


def test_eeg_band_helper():
    fs = 128
    t = np.arange(0, 30, 1 / fs)
    rng = np.random.default_rng(0)
    alpha = np.sin(2 * np.pi * 10 * t) + 0.1 * rng.standard_normal(len(t))
    beta = np.sin(2 * np.pi * 20 * t) + 0.1 * rng.standard_normal(len(t))
    flat = np.zeros(len(t))
    pa, pb, pf = (R.eeg_band_powers(x, fs) for x in (alpha, beta, flat))
    assert pa.alpha.min() > 0.8 and pb.beta.min() > 0.8
    assert pf.isna().all().all()
    assert list(pa.index) == [10, 20, 30]                       # epoch END times
