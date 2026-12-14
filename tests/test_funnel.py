import pandas as pd
from vitaldb_explorer.labelling import funnel as F, screening as S


def test_funnel_counts_first_failing_reason():
    ids = [1, 2, 3, 4]
    split = {1: "discovery", 2: "discovery", 3: "locked", 4: "locked"}
    reasons = pd.Series({1: "", 2: "no_etco2", 3: "age_under_min", 4: "no_etco2"})
    t = F.funnel_table(ids, split, reasons, ["age_under_min", "no_etco2"])
    last = t[t.step == "no_etco2"].set_index("split")
    assert last.excluded.to_dict() == {"discovery": 1, "locked": 1}
    assert last.remaining.to_dict() == {"discovery": 1, "locked": 0}


def test_header_reasons_and_marginal():
    cat = pd.DataFrame({"caseid": [1, 2], "age": [50, 50], "ane_type": ["General", "General"]})
    base = {"SNUADC/ART", "Solar8000/ART_MBP", "Solar8000/ART_SBP", "Solar8000/ART_DBP", "Solar8000/HR", "SNUADC/ECG_II",
            "BIS/EEG1_WAV", "SNUADC/PLETH", "BIS/BIS", "Orchestra/PPF20_CE", "Orchestra/RFTN20_CE", "Primus/CO2"}
    names = {1: base | {"Solar8000/ETCO2"}, 2: base}
    h = F.header_reasons([1, 2], names, cat)                                    # ETCO2 numeric is required by default
    assert h[1] == "" and h[2] == "no_etco2"
    assert F.header_reasons([2], names, cat, S.ScreenConfig(require_etco2=False))[2] == ""
    cat2 = pd.DataFrame({"caseid": [1, 2, 3], "ane_type": ["General", "Spinal", "General"],
                         "department": ["General surgery", "General surgery", "Thoracic surgery"]})
    b2 = base | {"Solar8000/ETCO2"}
    hh = F.header_reasons([1, 2, 3], {1: b2, 2: b2, 3: b2}, cat2)
    assert hh.tolist() == ["", "non_general_anaesthesia", "thoracic_or_cardiac"]


def test_regional_scan_and_category():
    r = F.scan_regional([(10, "EVENT", "Incision"), (5, "EVENT", "Erector spinae block")], opstart_s=10)
    assert r["n_hits"] == 1 and r["first_hit_rel_opstart_s"] == -5
    assert F.regional_category(r["texts"]) == "peripheral block"
    assert F.regional_category("spinal 12mg") == "neuraxial" and F.regional_category("") == "none"
