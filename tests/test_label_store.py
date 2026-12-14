import numpy as np
import pandas as pd
import pytest

from tests.synthetic_label import make_label_case
from vitaldb_explorer import data_access as da
from vitaldb_explorer.labelling import sources as SRC
from vitaldb_explorer.labelling import store as ST


def queue(n=12):
    return pd.DataFrame({
        "window_id": [f"{i}_1000" for i in range(n)], "case_id": range(n), "split": "discovery",
        "block_start_s": 1000, "block_end_s": 1300, "stratum": [("rule_positive", "quiet", "near_miss")[i % 3] for i in range(n)],
        "inclusion_prob": 0.5, "N_stratum": 10, "rater2": [i % 3 == 0 for i in range(n)]})


# ------------------------------------------------------------------ store
def test_append_only_revisions_and_final_label(tmp_path):
    s = ST.LabelStore(tmp_path / "r1.sqlite", "r1")
    assert s.add("w1", "nociceptive", time_spent_s=4.2, sweep_s=30, trend_span_s=600, viewed_frac=1.0, tracks_shown="EEG,ECG,MAP") == 1
    assert s.add("w1", "not_nociceptive") == 2                      # undo + re-score = new revision
    s.add("w2", "cannot_tell")
    assert s.current("w1") == "not_nociceptive"
    assert s.final_labels() == {"w1": "not_nociceptive", "w2": "cannot_tell"}
    rev = s.revisions_frame()
    assert list(rev[rev.window_id == "w1"].label) == ["nociceptive", "not_nociceptive"]   # history kept
    assert rev.tracks_shown.iloc[0] == "EEG,ECG,MAP" and (rev.research_mode == 0).all()


def test_store_rejects_bad_input_and_wrong_rater(tmp_path):
    s = ST.LabelStore(tmp_path / "r1.sqlite", "r1")
    with pytest.raises(ValueError):
        s.add("w", "maybe")
    s.close()
    with pytest.raises(ValueError, match="belongs to rater"):
        ST.LabelStore(tmp_path / "r1.sqlite", "r2")
    with pytest.raises(ValueError):
        ST.LabelStore(tmp_path / "x.sqlite", "  ")


def test_resume_after_reopen(tmp_path):
    p = tmp_path / "r1.sqlite"
    s = ST.LabelStore(p, "r1")
    s.add("w1", "nociceptive")
    s.close()
    assert ST.LabelStore(p, "r1").final_labels() == {"w1": "nociceptive"}


def test_order_is_blinded_reproducible_and_rater_specific():
    q = queue(30)
    a, a2, b = ST.window_order(q, "r1"), ST.window_order(q, "r1"), ST.window_order(q, "r2")
    assert a == a2 and a != b and sorted(a) == sorted(q.window_id)
    assert set(ST.window_order(q, "r2", role=2)) == set(q[q.rater2].window_id)
    strata = q.set_index("window_id").loc[a, "stratum"].tolist()
    assert strata != sorted(strata)                                   # not grouped by stratum


def test_export_has_training_columns(tmp_path):
    q = queue(6)
    s = ST.LabelStore(tmp_path / "r1.sqlite", "r1", ST.queue_hash(q))
    s.add("0_1000", "nociceptive")
    s.add("1_1000", "not_nociceptive")
    s.add("2_1000", "cannot_tell")
    s.add("2_1000", "nociceptive")                                    # revised
    res = ST.export_labels(s, q, tmp_path / "out")
    df = pd.read_csv(res["labels"])
    assert res["n_labelled"] == 3 and df.window_id.is_unique
    assert {"case_id", "split", "stratum", "inclusion_prob", "label", "label_binary", "revision", "rater_id"} <= set(df.columns)
    assert df.set_index("window_id").label_binary.to_dict() == {"0_1000": 1, "1_1000": 0, "2_1000": 1}
    assert len(pd.read_csv(res["revisions"])) == 4


def test_cannot_tell_has_no_binary_target(tmp_path):
    q = queue(3)
    s = ST.LabelStore(tmp_path / "r1.sqlite", "r1")
    s.add("0_1000", "cannot_tell")
    df = pd.read_csv(ST.export_labels(s, q, tmp_path / "o")["labels"])
    assert df.label_binary.isna().all()


def test_agreement_kappa():
    a = pd.DataFrame({"window_id": list("abcdef"), "label": ["nociceptive"] * 3 + ["not_nociceptive"] * 3})
    b = a.copy()
    k = ST.agreement(a, b)
    assert k["kappa_3class"] == 1.0 and k["n_shared"] == 6
    b.loc[[0, 3], "label"] = ["not_nociceptive", "nociceptive"]       # 2 of 6 disagree, balanced -> kappa 1/3
    assert ST.agreement(a, b)["kappa_3class"] == pytest.approx(1 / 3)
    b.loc[0, "label"] = "cannot_tell"
    k = ST.agreement(a, b)
    assert k["n_shared"] == 6 and k["n_binary"] == 5


# ------------------------------------------------------------------ sources
@pytest.fixture()
def live(tmp_path, monkeypatch):
    path = make_label_case(tmp_path / "c.vital", seed=1)
    monkeypatch.setattr(da, "case_source", lambda cid: path)
    da.clear_cache()
    return path


ROW = {"window_id": "1_3600", "case_id": 1, "block_start_s": 3600.0, "block_end_s": 3900.0}


def test_live_source_never_loads_drug_or_event_tracks(live):
    src = SRC.LiveSource()
    got = src.prepare(ROW, ["EEG", "ECG", "MAP", "Pleth", "Propofol Ce", "Remifentanil Ce"])
    assert set(got) == {"EEG", "ECG", "MAP", "Pleth"}
    loaded = src._store(1).loaded_names()
    assert loaded and not any(n.startswith("Orchestra/") or n == "EVENT" for n in loaded)
    assert src.get(ROW, "Propofol Ce", 0, 4000) is None


def test_live_source_has_no_look_ahead(live):
    src = SRC.LiveSource()
    src.prepare(ROW, ["MAP", "ECG"])
    for lg in ("MAP", "ECG"):
        td = src.get(ROW, lg, 3000, 99999)                            # caller asks for far beyond the end
        assert len(td.t) and td.t.max() <= ROW["block_end_s"] and td.t.min() >= 3000


def test_research_mode_serves_drug_and_is_off_by_default(live):
    src = SRC.LiveSource(research_mode=True)
    src.prepare(ROW, ["MAP", "Propofol Ce"])
    td = src.get(ROW, "Propofol Ce", 3000, 3900)
    assert td is not None and td.name == "Orchestra/PPF20_CE" and abs(td.v.mean() - 3.5) < 0.01
    assert SRC.LiveSource().research_mode is False


def test_pack_roundtrip_and_blinding(live, tmp_path):
    q = queue(1).assign(window_id="1_3600", case_id=1, block_start_s=3600.0, block_end_s=3900.0)
    src = SRC.LiveSource()
    root = SRC.build_pack(q, tmp_path / "pack", src, lead_s=900)
    pack = SRC.PackSource(root)
    assert pack.manifest["contains_drug_tracks"] is False
    live_td = src.get(ROW, "MAP", 3000, 3900)
    pk_td = pack.get(ROW, "MAP", 3000, 3900)
    assert pk_td.t.min() >= 3000 and np.allclose(pk_td.v, live_td.v, atol=1e-3)
    assert pack.get(ROW, "Propofol Ce", 0, 4000) is None
    assert set(pack.resolve(ROW, ["EEG", "ECG", "MAP", "Pleth", "Propofol Ce"])) == {"EEG", "ECG", "MAP", "Pleth"}
    assert pack.get(ROW, "MAP", 0, 99999).t.max() <= ROW["block_end_s"]
    with pytest.raises(ValueError):
        SRC.build_pack(q, tmp_path / "bad", SRC.LiveSource(research_mode=True))


def test_sections_are_stored_with_kinds_totals_and_derived_label(tmp_path):
    s = ST.LabelStore(tmp_path / "a.db", "CB")
    spans = [(10.0, 40.0, "nociceptive"), (100.0, 160.0, "not_nociceptive")]
    s.add("w1", spans=spans, block_s=300.0)
    s.add("w2", block_s=300.0)                                        # nothing marked -> not sure
    s.add("w3", spans=[(0.0, 20.0, "not_nociceptive")], block_s=300.0)
    assert s.final_labels() == {"w1": "nociceptive", "w2": "cannot_tell", "w3": "not_nociceptive"}
    assert s.current_spans("w1") == spans and s.current_spans("w2") == []
    f = s.final_frame().set_index("window_id")
    assert (f.loc["w1", "noci_s"], f.loc["w1", "not_s"], f.loc["w1", "unsure_s"]) == (30.0, 60.0, 210.0)
    with pytest.raises(ValueError):
        s.add("w4", spans=[(0.0, 5.0, "maybe")])


def test_old_label_files_gain_the_section_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
                     "CREATE TABLE revisions(rev_id INTEGER PRIMARY KEY AUTOINCREMENT, window_id TEXT NOT NULL, rater_id TEXT NOT NULL,"
                     "label TEXT NOT NULL, revision INTEGER NOT NULL, ts_utc TEXT NOT NULL, time_spent_s REAL, sweep_s REAL,"
                     "trend_span_s REAL, viewed_frac REAL, tracks_shown TEXT, panels_shown TEXT, research_mode INTEGER NOT NULL DEFAULT 0,"
                     "viewer_version TEXT, queue_hash TEXT, UNIQUE(window_id, rater_id, revision));"
                     "INSERT INTO meta VALUES('rater_id','CB');")
    db.commit(); db.close()
    s = ST.LabelStore(path, "CB")
    s.add("w1", "nociceptive")
    assert s.current_spans("w1") == []
