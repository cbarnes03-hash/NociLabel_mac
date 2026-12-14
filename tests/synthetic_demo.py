"""A small synthetic case set (with deliberate gaps) so the screening notebook can be run end to end offline."""
import hashlib
from pathlib import Path

import pandas as pd

from tests.synthetic_label import make_label_case


def split_of(cid: int) -> str:
    return "discovery" if int(hashlib.sha256(f"v1-{cid}".encode()).hexdigest(), 16) % 100 < 70 else "locked"


def make_demo_set(folder, n=30, minutes=60):
    """Returns (cases_df, catalogue_df, track_table_df, {case_id: file path})."""
    import vitaldb
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths, rows, trks = {}, [], []
    for cid in range(1, n + 1):
        omit, extra, age, ane = (), (), 40 + cid % 35, "General"
        if cid % 9 == 0:
            omit = ("Solar8000/ETCO2",)
        elif cid % 11 == 0:
            omit = ("Primus/CO2",)
        elif cid % 13 == 0:
            omit = ("SNUADC/PLETH",)
        elif cid % 14 == 0:
            omit = ("Solar8000/ART_MBP",)
        if cid % 17 == 0:
            age = 12
        dept, opname = "General surgery", "Colectomy"
        if cid % 19 == 0:
            ane = "Spinal"
        if cid % 6 == 0 and cid % 4 != 0:
            dept, opname = "Thoracic surgery", "Lobectomy"
        if cid % 4 == 0:
            extra = ((14, "ESP block 20 ml ropivacaine 0.2%"),)
        elif cid % 7 == 0:
            extra = ((50, "Spinal anaesthesia 12 mg bupivacaine"),)
        p = make_label_case(folder / f"d{cid}.vital", seed=cid, minutes=minutes, events=(("pain", 30, 33),),
                            omit=omit, extra_events=extra, ephedrine_at_min=45 if cid % 5 == 0 else None)
        paths[cid] = p
        rows.append({"caseid": cid, "age": age, "sex": "F" if cid % 2 else "M", "asa": 2, "emop": 0, "preop_htn": cid % 3 == 0,
                     "preop_dm": 0, "anestart": 0.0, "aneend": minutes * 60.0, "opstart": 1200.0, "ane_type": ane, "department": dept, "opname": opname})
        vf = vitaldb.VitalFile(p)
        trks += [{"caseid": cid, "tname": n_, "tid": i} for i, n_ in enumerate(vf.trks)]
    cat = pd.DataFrame(rows)
    return pd.DataFrame({"caseid": cat.caseid}), cat, pd.DataFrame(trks), paths
