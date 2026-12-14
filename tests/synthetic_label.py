"""Synthetic multi-hour .vital file with every track the labelling pipeline needs (offline tests)."""
from __future__ import annotations

import numpy as np

from tests.test_rules import make_case

WAVE_SR = {"SNUADC/ECG_II": 100.0, "SNUADC/PLETH": 100.0, "SNUADC/ART": 100.0, "BIS/EEG1_WAV": 64.0, "Primus/CO2": 50.0}


def make_label_case(path, seed=0, minutes=180, events=(("pain", 60, 63),), omit=(), volatile=False,
                    ephedrine_at_min=None, phen_step_at_min=None, start_unix=4_000_000_000.0, extra_events=()):
    import vitaldb

    df = make_case(seed=seed, minutes=minutes, events=events)
    t = df.index.values
    dur = float(t[-1] + 2.0)
    vf = vitaldb.VitalFile()
    t0 = start_unix

    def num(name, tt, vals, unit=""):
        if name in omit:
            return
        vf.add_track(name, [{"dt": t0 + float(a), "val": float(b)} for a, b in zip(tt, vals)], srate=0, unit=unit)

    num("Solar8000/HR", t, df.hr, "/min")
    num("Solar8000/ART_MBP", t, df["map"], "mmHg")
    num("Solar8000/ART_SBP", t, df.sbp, "mmHg")
    num("Solar8000/ART_DBP", t, df.dbp, "mmHg")
    num("Solar8000/ETCO2", t, df.etco2, "mmHg")
    num("Solar8000/BT", t, df.bt, "C")
    t1 = np.arange(0, dur, 1.0)
    num("BIS/BIS", t1, np.interp(t1, t, df.bis), "")
    num("BIS/SR", t1, np.interp(t1, t, df.sr), "%")
    num("BIS/SQI", t1, np.full(len(t1), 90.0), "")
    num("BIS/SEF", t1, 12.0 + 0.1 * (np.interp(t1, t, df.bis) - 50), "Hz")
    tn = np.arange(60.0, dur, 180.0)                 # intermittent cuff readings every 3 min
    num("Solar8000/NIBP_SBP", tn, np.interp(tn, t, df.sbp) - 4, "mmHg")
    num("Solar8000/NIBP_DBP", tn, np.interp(tn, t, df.dbp) + 2, "mmHg")
    num("Solar8000/NIBP_MBP", tn, np.interp(tn, t, df["map"]), "mmHg")
    num("BIS/MF", t1, np.full(len(t1), 9.5), "Hz")
    num("Solar8000/PLETH_SPO2", t1, np.full(len(t1), 98.0), "%")
    # propofol Ce: on at 1 min, steady 3.5, stopped 10 min before the end and decaying
    ce = np.where(t1 < 60, 0.0, 3.5)
    stop = dur - 600
    ce = np.where(t1 > stop, 3.5 * np.exp(-(t1 - stop) / 120.0), ce)
    num("Orchestra/PPF20_CE", t1, ce, "ug/mL")
    num("Orchestra/RFTN20_CE", t1, np.where(t1 < 60, 0.0, 4.0), "ng/mL")
    if volatile:
        num("Primus/EXP_SEVO", np.arange(0, dur, 7.0), np.full(len(np.arange(0, dur, 7.0)), 1.5), "%")
    if phen_step_at_min is not None:
        tr = np.arange(0, dur, 5.0)
        rate = np.where(tr >= phen_step_at_min * 60, 0.5, 0.2)
        num("Orchestra/PHEN_RATE", tr, rate, "mL/hr")

    rng = np.random.default_rng(seed)
    for name, sr in WAVE_SR.items():
        if name in omit:
            continue
        n = int(dur * sr)
        tt = np.arange(n) / sr
        hr = np.interp(tt, t, df.hr.values)
        frac = np.cumsum(hr / 60.0 / sr) % 1.0
        g = lambda c, w: np.exp(-(((frac - c) / w) ** 2))
        pulse = np.where(frac < 0.18, frac / 0.18, np.exp(-(frac - 0.18) / 0.22)) + 0.12 * g(0.45, 0.03)
        if name == "SNUADC/ECG_II":
            vals = g(0.12, 0.012) - 0.15 * g(0.09, 0.01) - 0.2 * g(0.15, 0.01) + 0.25 * g(0.38, 0.05) \
                + 0.12 * g(0.02, 0.03) + 0.02 * rng.standard_normal(n)
        elif name == "SNUADC/ART":
            sbp, dbp = np.interp(tt, t, df.sbp.values), np.interp(tt, t, df.dbp.values)
            vals = dbp + (sbp - dbp) * pulse / 1.1 + 0.4 * rng.standard_normal(n)
        elif name == "SNUADC/PLETH":
            ppv = np.interp(tt, t, (df.sbp - df.dbp).values)
            vals = 50 + 0.5 * ppv * pulse + 1.5 * np.sin(2 * np.pi * 0.25 * tt) + 0.2 * rng.standard_normal(n)
        elif name == "Primus/CO2":                   # capnogram: 14 breaths/min, plateau at the end-tidal value
            ph = (tt * 14.0 / 60.0) % 1.0
            et = np.interp(tt, t, df.etco2.values)
            vals = et * (1 / (1 + np.exp(-(ph - 0.05) * 90)) * (1 - 1 / (1 + np.exp(-(ph - 0.45) * 90)))) \
                + 0.3 * rng.standard_normal(n)
        else:                                        # EEG: alpha fades and beta grows as BIS rises
            bis = np.interp(tt, t, df.bis.values)
            alpha = 25 * np.clip((60 - bis) / 20, 0.1, 1.5)
            beta = 3 + 0.35 * np.maximum(bis - 45, 0)
            vals = (alpha * np.sin(2 * np.pi * 10 * tt) + 30 * np.sin(2 * np.pi * 1.5 * tt + 0.7)
                    + beta * np.sin(2 * np.pi * 20 * tt) + 6 * rng.standard_normal(n))
        vals = vals.astype(np.float32)
        step = int(10 * sr)
        recs = [{"dt": t0 + float(tt[i]), "val": vals[i:i + step]} for i in range(0, n, step)]
        vf.add_track(name, recs, srate=sr, unit="")

    ev = [{"dt": t0 + 60.0, "val": "Induction"}, {"dt": t0 + 20 * 60.0, "val": "Incision"}]
    if ephedrine_at_min is not None:
        ev.append({"dt": t0 + ephedrine_at_min * 60.0, "val": "Ephedrine 6 mg bolus"})
    ev += [{"dt": t0 + float(m) * 60.0, "val": txt} for m, txt in extra_events]
    vf.add_track("EVENT", ev, srate=0)
    vf.dtstart = t0
    vf.dtend = t0 + dur
    vf.to_vital(str(path))
    return str(path)
