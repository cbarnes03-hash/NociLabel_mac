"""Where the labelling page gets signal data for a window.

Blinding is enforced HERE, not in the interface: in labelling mode a source never loads, caches or returns drug
(Orchestra) or event/text tracks, and it never returns a sample later than the window end (no look-ahead).

LiveSource : downloads/caches tracks through the explorer's CaseStore (needs internet).
PackSource : reads a pre-built folder of per-window .npz files (offline; drug data physically absent).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..data_access import KIND_NUMERIC, KIND_WAVE, CaseStore, fetch_case_header

# Display lanes: logical track -> candidate VitalDB tracks (first present wins).
# The MAP lane shows the arterial pressure waveform when recorded, else the numeric MAP trend.
LANE_TRACKS = {
    "ECG": ["SNUADC/ECG_II", "SNUADC/ECG_V5"],
    "MAP": ["SNUADC/ART", "Solar8000/ART_MBP"],
    "Pleth": ["SNUADC/PLETH"],
    "CO2": ["Primus/CO2"],
    "EEG": ["BIS/EEG1_WAV", "BIS/EEG2_WAV"],
}
LOGICAL_TRACKS = LANE_TRACKS              # older name
# Numeric panels (values read at the playhead). Keys start with "n.".
NUMERIC_TRACKS = {
    "n.HR": ["Solar8000/HR"],
    "n.MAP": ["Solar8000/ART_MBP"],
    "n.SBP": ["Solar8000/ART_SBP"],
    "n.DBP": ["Solar8000/ART_DBP"],
    "n.NIBP_SBP": ["Solar8000/NIBP_SBP"],   # cuff pressure (intermittent): shown only where recorded
    "n.NIBP_DBP": ["Solar8000/NIBP_DBP"],
    "n.NIBP_MAP": ["Solar8000/NIBP_MBP"],
    "n.BIS": ["BIS/BIS"],
    "n.SR": ["BIS/SR"],
    "n.SEF": ["BIS/SEF"],
    "n.MF": ["BIS/MF"],                   # median frequency: shown only where recorded
    "n.EtCO2": ["Solar8000/ETCO2", "Primus/ETCO2"],
    "n.SpO2": ["Solar8000/PLETH_SPO2"],
    "n.Temp": ["Solar8000/BT"],
}
RESEARCH_TRACKS = {                       # only ever served when research_mode=True
    "Propofol Ce": ["Orchestra/PPF20_CE"],
    "Remifentanil Ce": ["Orchestra/RFTN20_CE", "Orchestra/RFTN50_CE"],
}
DEFAULT_LOGICAL = ["ECG", "MAP", "CO2", "EEG"]
CORE_NUMERICS = ["n.HR", "n.MAP", "n.SBP", "n.DBP", "n.BIS", "n.SR", "n.SEF", "n.MF", "n.NIBP_SBP", "n.NIBP_DBP", "n.NIBP_MAP", "n.EtCO2", "n.SpO2"]   # side panels + trend strip


@dataclass
class TrackData:
    logical: str
    name: str
    kind: str
    unit: str
    t: np.ndarray
    v: np.ndarray


def logical_map(research_mode: bool) -> dict[str, list[str]]:
    return {**LANE_TRACKS, **NUMERIC_TRACKS, **(RESEARCH_TRACKS if research_mode else {})}


def lane_map(research_mode: bool) -> dict[str, list[str]]:
    """Only what can be chosen as a display lane."""
    return {**LANE_TRACKS, **(RESEARCH_TRACKS if research_mode else {})}


class LiveSource:
    def __init__(self, research_mode: bool = False, open_case: Optional[Callable[[int], CaseStore]] = None,
                 keep: int = 3):
        self.research_mode = research_mode
        self._open = open_case or (lambda cid: CaseStore(fetch_case_header(cid)))
        self._stores: dict[int, CaseStore] = {}
        self._keep = keep
        self._lock = threading.RLock()          # prepare() runs in worker threads, get() on the GUI thread

    def _store(self, case_id: int) -> CaseStore:
        cid = int(case_id)
        with self._lock:
            if cid not in self._stores:
                if len(self._stores) >= self._keep:
                    self._stores.pop(next(iter(self._stores)))
                self._stores[cid] = self._open(cid)
            return self._stores[cid]

    def resolve(self, row, logicals) -> dict[str, str]:
        """logical -> actual track name present in this case (absent ones are left out)."""
        st = self._store(row["case_id"])
        out = {}
        for lg in logicals:
            for cand in logical_map(self.research_mode).get(lg, []):
                if cand in st.header.tracks:
                    out[lg] = cand
                    break
        return out

    def prepare(self, row, logicals, cancel=None, progress=None) -> dict[str, str]:
        """Blocking (run in a worker thread). Downloads only the tracks that were asked for."""
        res = self.resolve(row, logicals)
        if res:
            self._store(row["case_id"]).ensure_tracks(list(res.values()), cancel, progress)
        return res

    def get(self, row, logical: str, t0: float, t1: float) -> Optional[TrackData]:
        if logical not in logical_map(self.research_mode):
            return None
        names = self.resolve(row, [logical])
        if logical not in names:
            return None
        raw = self._store(row["case_id"]).get(names[logical])
        if raw is None:
            return None
        t1 = min(float(t1), float(row["block_end_s"]))            # no look-ahead, whatever the caller asks
        t, v = raw.window(float(t0), t1)
        return TrackData(logical, raw.info.name, raw.info.kind, raw.info.unit, np.asarray(t), np.asarray(v))


class PackSource:
    """Offline source over a folder written by `build_pack`."""

    def __init__(self, root, research_mode: bool = False):
        self.root = Path(root)
        self.research_mode = False                                  # a pack never contains drug data
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self._cache: dict[str, dict] = {}

    def _load(self, window_id: str):
        if window_id not in self._cache:
            if len(self._cache) > 4:
                self._cache.pop(next(iter(self._cache)))
            z = np.load(self.root / f"{window_id}.npz", allow_pickle=False)
            self._cache[window_id] = {k: z[k] for k in z.files}
        return self._cache[window_id]

    def resolve(self, row, logicals) -> dict[str, str]:
        z = self._load(row["window_id"])
        return {lg: str(z[f"{lg}__name"]) for lg in logicals if f"{lg}__name" in z}

    def prepare(self, row, logicals, cancel=None, progress=None) -> dict[str, str]:
        return self.resolve(row, logicals)

    def get(self, row, logical: str, t0: float, t1: float) -> Optional[TrackData]:
        z = self._load(row["window_id"])
        if f"{logical}__t" not in z:
            return None
        t, v = z[f"{logical}__t"], z[f"{logical}__v"]
        t1 = min(float(t1), float(row["block_end_s"]))
        m = (t >= t0) & (t <= t1)
        return TrackData(logical, str(z[f"{logical}__name"]), str(z[f"{logical}__kind"]), str(z[f"{logical}__unit"]),
                         t[m], v[m])


PACK_LOGICALS = tuple(LANE_TRACKS) + tuple(NUMERIC_TRACKS)


def build_pack(queue, root, source: LiveSource, logicals=PACK_LOGICALS, lead_s: float = 1800.0,
               progress=None, cancel=None) -> Path:
    """Write one .npz per queued window: every requested track from (block_end - lead_s) to block_end.
    Hand the folder to the labeller instead of giving them internet access to VitalDB."""
    if source.research_mode:
        raise ValueError("Packs for labelling must be built with research_mode=False.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for i, (_, row) in enumerate(queue.iterrows(), 1):
        if cancel:
            cancel.check()
        if progress:
            progress(f"Packing window {i}/{len(queue)}...")
        source.prepare(row, logicals, cancel, progress)
        arrays = {}
        for lg in logicals:
            td = source.get(row, lg, row["block_end_s"] - lead_s, row["block_end_s"])
            if td is None:
                continue
            arrays.update({f"{lg}__t": td.t, f"{lg}__v": td.v.astype(np.float32), f"{lg}__name": td.name,
                           f"{lg}__kind": td.kind, f"{lg}__unit": td.unit})
        np.savez_compressed(root / f"{row['window_id']}.npz", **arrays)
    (root / "manifest.json").write_text(json.dumps(
        {"n_windows": int(len(queue)), "logicals": list(logicals), "lead_s": lead_s,
         "contains_drug_tracks": False}, indent=2), encoding="utf-8")
    return root
