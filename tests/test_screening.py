import numpy as np
import pandas as pd
import pytest

from tests.synthetic_label import make_label_case
from vitaldb_explorer import data_access as da
from vitaldb_explorer.labelling import rules as R
from vitaldb_explorer.labelling import screening as S

CLIN = {"age": 55, "sex": "F", "asa": 2, "emop": 0, "preop_htn": 1, "preop_dm": 0, "anestart": 0.0, "opstart": 1200.0}


@pytest.fixture()
def route(tmp_path, monkeypatch):
    """case_id -> synthetic file; returns a helper to register cases."""
    paths = {}
    monkeypatch.setattr(da, "case_source", lambda cid: paths[int(cid)])
    da.clear_cache()

    def add(cid, **kw):
        paths[cid] = make_label_case(tmp_path / f"c{cid}.vital", **kw)
        return cid
    return add


def open_case(cid, clin=CLIN):
    return da.CaseStore(da.fetch_case_header(cid, use_cache=False, clinical=clin))


def test_eligible_case_gets_blocks_and_rule_positive(route):
    cid = route(1, seed=1)
    res = S.screen_case(open_case(cid), CLIN)
    assert res.reason == ""
    b = res.blocks
    assert 300 < res.induction_end_s < 400 and res.emergence_start_s > 9000
    assert set(b.status) == {"ok"}
    hit = b[(b.block_start_s <= 62 * 60) & (b.block_end_s > 62 * 60)].iloc[0]
    assert hit.stratum == "rule_positive"
    assert hit.ctx_age == 55 and hit.ctx_preop_htn == 1
    assert not hit.event_opstart_within_5min                        # incision is at 20 min, far from 60-65
    near_op = b[(b.block_start_s <= 1200) & (b.block_end_s + 300 > 1200)]
    assert len(near_op) == 0 or near_op.event_opstart_within_5min.any()
    assert b.event_opstart_within_5min.dtype == bool


@pytest.mark.parametrize("omit,reason", [
    (("SNUADC/ART",), "no_abp_waveform"), (("BIS/EEG1_WAV",), "no_eeg_waveform"),
    (("SNUADC/ECG_II",), "no_ecg_waveform"), (("Primus/CO2",), "no_co2_waveform"),
    (("Orchestra/PPF20_CE", "Orchestra/RFTN20_CE"), "no_tci"), (("Solar8000/ETCO2",), "no_etco2")])
def test_eligibility_reasons(route, omit, reason):
    cid = route(2, seed=2, omit=omit)
    res = S.screen_case(open_case(cid), CLIN)
    assert res.reason == reason and res.blocks.empty


def test_either_tci_drug_is_acceptable(route):
    only_remi = route(8, seed=8, omit=("Orchestra/PPF20_CE",))
    only_ppf = route(9, seed=9, omit=("Orchestra/RFTN20_CE",))
    assert S.screen_case(open_case(only_remi), CLIN).reason != "no_tci"
    assert S.screen_case(open_case(only_ppf), CLIN).reason == ""


def test_age_exclusion(route):
    cid = route(3, seed=3)
    cfg = S.ScreenConfig(min_age=18)                                 # all ages are kept by default
    assert S.screen_case(open_case(cid), {**CLIN, "age": 12}, cfg).reason == "age_under_min"
    assert S.screen_case(open_case(cid), {**CLIN, "age": 12}).reason == ""


def test_clinical_exclusions():
    c = S.clinical_reason
    assert c({"ane_type": "General", "department": "General surgery", "optype": "Colorectal", "opname": "Right hemicolectomy"}) == ""
    assert c({"ane_type": "Spinal"}) == "non_general_anaesthesia"
    assert c({"ane_type": "Sedationalgesia"}) == "non_general_anaesthesia"
    assert c({"ane_type": "General", "department": "Thoracic surgery"}) == "thoracic_or_cardiac"
    assert c({"ane_type": "General", "opname": "Coronary artery bypass grafting"}) == "thoracic_or_cardiac"
    assert c({"ane_type": "Spinal"}, S.ScreenConfig(general_only=False)) == ""


def test_pleth_and_numeric_gaps_are_not_first_pass(route):
    cid = route(7, seed=7, omit=("SNUADC/PLETH", "Orchestra/RFTN20_CE", "BIS/BIS"))
    assert S.screen_case(open_case(cid), CLIN).reason == ""


def test_volatile_agent_excludes(route):
    cid = route(4, seed=4, volatile=True)
    assert S.screen_case(open_case(cid), CLIN).reason == "not_tiva_volatile"


def test_vasoactive_bolus_masks_block_but_opioid_surge_does_not(route):
    cid = route(5, seed=5, ephedrine_at_min=61.5)
    res = S.screen_case(open_case(cid), CLIN)
    hit = res.blocks[(res.blocks.block_start_s <= 62 * 60) & (res.blocks.block_end_s > 62 * 60)].iloc[0]
    assert hit.status.startswith("masked:vasoactive bolus")
    assert (res.blocks.status == "ok").sum() > 20


def test_vasoactive_infusion_step_is_masked(route):
    cid = route(6, seed=6, phen_step_at_min=100)
    res = S.screen_case(open_case(cid), CLIN)
    assert res.blocks.status.str.startswith("masked:vasoactive infusion step").any()


def test_maintenance_bounds_function():
    t = np.arange(0, 1000.0)
    ce = np.where(t < 50, 0, 3.0)
    ce = np.where(t > 800, 3.0 * np.exp(-(t - 800) / 30), ce)
    ind, em = S.maintenance_bounds(t, ce)
    assert ind == 350.0 and 800 <= em <= 840
    assert S.maintenance_bounds(t, np.zeros_like(t)) is None


def test_screen_cases_queue_and_files(route, tmp_path):
    ids = [route(10 + i, seed=10 + i, events=[("pain", 60 + 5 * i, 63 + 5 * i), ("hr_only", 120, 123)])
           for i in range(4)]
    route(99, seed=99, omit=("SNUADC/ART",))
    cat = pd.DataFrame([{"caseid": c, **CLIN} for c in ids + [99]])
    split = {c: ("discovery" if c % 2 == 0 else "locked") for c in ids + [99]}
    frame, log = S.screen_cases(ids + [99], split, cat)
    assert set(log.case_id) == set(ids + [99])                       # every case has a row
    assert log.set_index("case_id").loc[99, "reason"] == "no_abp_waveform"
    assert set(frame.split) == {"discovery", "locked"}
    q = S.build_queue(frame, {"discovery": {"rule_positive": 3, "near_miss": 2, "detector": 1, "quiet": 5}},
                      shared_frac=0.5)
    assert set(q.split) == {"discovery"} and q.window_id.is_unique
    assert q.groupby("stratum").size().to_dict()["quiet"] == 5
    assert {"inclusion_prob", "rater2", "block_start_s", "stratum"} <= set(q.columns)
    path = S.write_queue(q, tmp_path / "out", R.Config())
    assert path.exists() and (tmp_path / "out" / "queue_meta.json").exists()
    q2 = S.build_queue(frame, {"discovery": {"rule_positive": 3, "near_miss": 2, "detector": 1, "quiet": 5}},
                       shared_frac=0.5)
    pd.testing.assert_frame_equal(q, q2)                              # reproducible


def test_locked_windows_all_go_to_second_rater(route):
    ids = [route(20 + i, seed=20 + i) for i in range(2)]
    cat = pd.DataFrame([{"caseid": c, **CLIN} for c in ids])
    frame, _ = S.screen_cases(ids, {c: "locked" for c in ids}, cat)
    q = S.build_queue(frame, {"locked": {"rule_positive": 1, "near_miss": 1, "detector": 1, "quiet": 2}},
                      shared_frac=0.0)
    assert q.rater2.all()
