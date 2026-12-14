import pandas as pd
import pytest

from tests.synthetic_label import make_label_case
from vitaldb_explorer import data_access as da
from vitaldb_explorer.labelling import cli
from vitaldb_explorer.labelling import sources as SRC
from vitaldb_explorer.labelling import store as ST

CLIN = {"age": 60, "sex": "M", "asa": 2, "emop": 0, "preop_htn": 0, "preop_dm": 0, "anestart": 0.0, "opstart": 1200.0}


@pytest.fixture()
def files(tmp_path, monkeypatch):
    paths = {}
    ids = [1, 2, 3, 4]
    for i in ids:
        paths[i] = make_label_case(tmp_path / f"c{i}.vital", seed=i, minutes=150,
                                   events=[("pain", 60 + i, 63 + i), ("hr_only", 100, 103)])
    monkeypatch.setattr(da, "case_source", lambda cid: paths[int(cid)])
    da.clear_cache()
    pd.DataFrame({"caseid": ids}).to_csv(tmp_path / "cases.csv", index=False)
    pd.DataFrame({"caseid": ids, "split": ["discovery", "locked", "discovery", "locked"]}).to_csv(
        tmp_path / "split.csv", index=False)
    pd.DataFrame([{"caseid": i, **CLIN} for i in ids]).to_csv(tmp_path / "cat.csv", index=False)
    return tmp_path


def test_screen_dry_run_samples_discovery_only(files, capsys):
    q = '{"discovery": {"rule_positive": 3, "near_miss": 2, "detector": 1, "quiet": 4}}'
    rc = cli.main(["screen", "--cases", str(files / "cases.csv"), "--split", str(files / "split.csv"),
                   "--catalogue", str(files / "cat.csv"), "--out", str(files / "o"), "--quotas", q])
    assert rc == 0
    out = files / "o"
    for f in ("case_log.csv", "frame.csv", "flow_summary.csv", "queue.csv", "queue_meta.json"):
        assert (out / f).exists(), f
    queue = pd.read_csv(out / "queue.csv")
    assert set(queue.split) == {"discovery"}                         # locked cases screened, never sampled
    assert set(pd.read_csv(out / "frame.csv").split) == {"discovery", "locked"}
    assert "Frame (blocks) by status and stratum" in capsys.readouterr().out


def test_screen_rejects_incomplete_split(files):
    pd.DataFrame({"caseid": [1, 2], "split": ["discovery", "locked"]}).to_csv(files / "split.csv", index=False)
    assert cli.main(["screen", "--cases", str(files / "cases.csv"), "--split", str(files / "split.csv"),
                     "--catalogue", str(files / "cat.csv"), "--out", str(files / "o")]) == 2


def test_pack_command_and_agreement(files):
    cli.main(["screen", "--cases", str(files / "cases.csv"), "--split", str(files / "split.csv"),
              "--catalogue", str(files / "cat.csv"), "--out", str(files / "o"),
              "--quotas", '{"discovery": {"rule_positive": 1, "near_miss": 1, "detector": 1, "quiet": 1}}'])
    assert cli.main(["pack", "--queue", str(files / "o" / "queue.csv"), "--out", str(files / "pack"),
                     "--lead-min", "10"]) == 0
    assert SRC.PackSource(files / "pack").manifest["contains_drug_tracks"] is False
    a = pd.DataFrame({"window_id": list("abcd"), "label": ["nociceptive", "not_nociceptive"] * 2})
    a.to_csv(files / "a.csv", index=False)
    a.to_csv(files / "b.csv", index=False)
    assert cli.main(["agreement", "--a", str(files / "a.csv"), "--b", str(files / "b.csv")]) == 0


def test_demo_queue_from_case_ids(files):
    rc = cli.main(["demo", "--cases", "1", "3", "--catalogue", str(files / "cat.csv"), "--out", str(files / "d"),
                   "--windows", "6"])
    assert rc == 0
    q = pd.read_csv(files / "d" / "queue.csv")
    assert 0 < len(q) <= 6 and set(q.case_id) <= {1, 3} and q.rater2.all()
