"""Researcher-side commands (no GUI).

  screen     cases.csv + split.csv  ->  case_log.csv, frame.csv, flow_summary.csv, queue.csv, queue_meta.json
  demo       a few case IDs        ->  a small test queue.csv (no split file; for trying the app)
  pack       queue.csv              ->  offline pack folder for the labeller (no drug data, no internet needed)
  agreement  two labels_final_*.csv ->  Cohen's kappa (3-class and binary)

`screen` with no 'locked' key in --quotas is the DRY RUN on discovery cases: nothing is labelled and the locked
cases are screened for the frame counts but never sampled.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .. import data_access as da
from . import rules as R
from . import screening as S
from . import sources as SRC
from . import store as ST


def _read_quotas(arg: str | None) -> dict:
    if not arg:
        return {"discovery": R.DEFAULT_QUOTAS}
    p = Path(arg)
    return json.loads(p.read_text(encoding="utf-8") if p.exists() else arg)


def cmd_screen(a) -> int:
    cases = pd.read_csv(a.cases)
    ids = [int(c) for c in cases["caseid"]]
    split = pd.read_csv(a.split).set_index("caseid")["split"].to_dict()
    missing = [c for c in ids if c not in split]
    if missing:
        print(f"split file has no entry for {len(missing)} case(s), e.g. {missing[:5]}. The split must be assigned "
              f"on the FULL case list before screening.", file=sys.stderr)
        return 2
    bad = set(split.values()) - {"discovery", "locked"}
    if bad:
        print(f"split values must be 'discovery' or 'locked', found {sorted(bad)}", file=sys.stderr)
        return 2
    cat = pd.read_csv(a.catalogue) if a.catalogue else da.load_catalogue()[0]
    if a.max_cases:
        ids = ids[: a.max_cases]
    rules_cfg = R.Config(drop_continuation=a.drop_continuation)
    cfg = S.ScreenConfig(rules=rules_cfg, require_etco2=not a.no_etco2_req, require_co2_wave=not a.no_co2_wave_req,
                          general_only=not a.allow_non_general, exclude_thoracic_cardiac=not a.allow_thoracic_cardiac)
    frame, log = S.screen_cases(ids, split, cat, cfg, progress=lambda m: print(m, flush=True) if a.verbose else None,
                                cache_dir=a.cache_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / "case_log.csv", index=False)
    if frame.empty:
        print("No case produced any usable block; see case_log.csv for the reasons.")
        return 1
    frame.to_csv(out / "frame.csv", index=False)
    flow = R.frame_summary(frame)
    flow.to_csv(out / "flow_summary.csv")
    quotas = _read_quotas(a.quotas)
    queue = S.build_queue(frame, quotas, a.shared_frac)
    S.write_queue(queue, out, rules_cfg, quotas, {"n_cases_requested": len(ids)})
    print("\nCases by outcome:\n", log.groupby(["split", "reason"]).size().unstack(fill_value=0).T.to_string())
    print("\nFrame (blocks) by status and stratum:\n", flow.to_string())
    print(f"\nQueue: {len(queue)} windows -> {out / 'queue.csv'}")
    if len(queue):
        print(queue.groupby(["split", "stratum"]).agg(n=("window_id", "size"), prob=("inclusion_prob", "mean")).to_string())
        per_case = queue.groupby("case_id").size()
        print(f"Windows per case: median {per_case.median():g}, max {per_case.max()}")
    return 0


def cmd_demo(a) -> int:
    """Quick test queue from a few case IDs: no split file needed. NOT for real labelling (all cases are treated as
    discovery and quotas are tiny); use `screen` for the real queue."""
    ids = [int(c) for c in a.cases]
    cat = pd.read_csv(a.catalogue) if a.catalogue else da.load_catalogue()[0]
    cfg = S.ScreenConfig(rules=R.Config())
    frame, log = S.screen_cases(ids, {c: "discovery" for c in ids}, cat, cfg,
                                progress=lambda m: print(m, flush=True))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / "case_log.csv", index=False)
    if frame.empty:
        print("No usable windows. Reasons per case:\n", log[["caseid", "reason"]].to_string(index=False))
        print("Try other case IDs: a case needs TIVA with invasive arterial pressure, ECG, EEG (BIS) and pleth waveforms.")
        return 1
    n = a.windows
    quotas = {"discovery": {"rule_positive": max(1, n // 3), "near_miss": max(1, n // 6), "detector": max(1, n // 6),
                            "quiet": max(1, n - n // 3 - 2 * (n // 6))}}
    queue = S.build_queue(frame, quotas, 1.0)
    S.write_queue(queue, out, R.Config(), quotas, {"demo": True})
    print(f"\nDemo queue: {len(queue)} windows from {queue.case_id.nunique()} case(s) -> {out / 'queue.csv'}")
    return 0


def cmd_pack(a) -> int:
    q = pd.read_csv(a.queue)
    src = SRC.LiveSource(research_mode=False)
    SRC.build_pack(q, a.out, src, lead_s=a.lead_min * 60.0, progress=lambda m: print(m, flush=True))
    print(f"Pack written to {a.out}")
    return 0


def cmd_agreement(a) -> int:
    print(json.dumps(ST.agreement(pd.read_csv(a.a), pd.read_csv(a.b)), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vitaldb_explorer.labelling.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen", help="screen cases, build the frame and the sampling queue")
    s.add_argument("--cases", required=True, help="CSV with a 'caseid' column (the full case list)")
    s.add_argument("--split", required=True, help="CSV with 'caseid' and 'split' (discovery|locked) for every case")
    s.add_argument("--out", required=True)
    s.add_argument("--catalogue", help="catalogue CSV (default: VitalDB cases.csv via the explorer cache)")
    s.add_argument("--quotas", help='JSON or JSON file, e.g. {"discovery": {"rule_positive": 300, ...}}')
    s.add_argument("--shared-frac", type=float, default=0.2, help="share of non-locked windows given to rater 2")
    s.add_argument("--drop-continuation", action="store_true")
    s.add_argument("--max-cases", type=int, help="screen only the first N cases (smoke test)")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--cache-dir", help="save each screened case here so an interrupted run resumes")
    s.add_argument("--no-etco2-req", action="store_true", help="do NOT require an end-tidal CO2 numeric (required by default)")
    s.add_argument("--no-co2-wave-req", action="store_true", help="do NOT require the CO2 waveform (capnogram)")
    s.add_argument("--allow-non-general", action="store_true", help="keep spinal/epidural/sedation cases (default: general anaesthesia only)")
    s.add_argument("--allow-thoracic-cardiac", action="store_true", help="keep thoracic/cardiac cases (default: excluded)")
    s.set_defaults(fn=cmd_screen)
    d = sub.add_parser("demo", help="quick test queue from a few case IDs (no split file; not for real labelling)")
    d.add_argument("--cases", nargs="+", required=True, help="VitalDB case IDs, e.g. 100 101 102")
    d.add_argument("--out", default="demo")
    d.add_argument("--windows", type=int, default=12, help="approximate number of windows")
    d.add_argument("--catalogue")
    d.set_defaults(fn=cmd_demo)
    p = sub.add_parser("pack", help="build an offline pack for the labeller")
    p.add_argument("--queue", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lead-min", type=float, default=30.0, help="minutes of context kept before each window end")
    p.set_defaults(fn=cmd_pack)
    g = sub.add_parser("agreement", help="inter-rater agreement on shared windows")
    g.add_argument("--a", required=True)
    g.add_argument("--b", required=True)
    g.set_defaults(fn=cmd_agreement)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
