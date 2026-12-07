"""Recalibrate z-normalised LORO down to a MATCHED false-alarm rate.

analysis_calibration_far.py measured, at per-detector nominal rate 0.01:

    pooled-LORO (published)  FAR = 0.0167   coverage 11/19 = 0.579
    znorm-LORO               FAR = 0.0192   coverage 18/19 = 0.947

znorm is at 1.15x the published scheme's false-alarm rate, so its coverage is
NOT yet comparable: part of the gain may simply be bought with specificity.
That is precisely the error the paper's matched-specificity audit exists to
expose, so the comparison must be made at matched FAR.

This searches for the per-detector nominal rate at which znorm-LORO achieves the
same family-level FAR as the published scheme, then reports coverage there.
Coverage is cheap (no surrogates), so it is computed at every candidate; the
expensive FAR measurement runs at each candidate too, since that is what
determines which candidate is the matched one.

Note on the baseline: 0.0167 is THIS script's measurement of the published
scheme under 250 surrogates; the manuscript reports 0.02 under 400. The
difference is surrogate noise. The internal comparison uses the same-run
baseline, not the manuscript's figure, so both sides are measured identically.

usage: python3 analysis_znorm_matched.py --data <npz dir>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_s = importlib.util.spec_from_file_location(
    "far", os.path.join(HERE, "analysis_calibration_far.py"))
far = importlib.util.module_from_spec(_s)
_s.loader.exec_module(far)
aud = far.aud

_s2 = importlib.util.spec_from_file_location(
    "cal", os.path.join(HERE, "analysis_calibration_schemes.py"))
cal = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(cal)

from enhanced_ews_pipeline import detect_persistent_failure  # noqa: E402


def coverage(scheme, data, fpr):
    conf = cov = 0
    leads = []
    saved = cal.FPR
    cal.FPR = fpr
    try:
        for name, (runs, alphas, uses_auroc, meta) in data.items():
            onsets, _ = cal.evaluate(scheme, runs, alphas, meta)
            for i, run in enumerate(runs):
                f = detect_persistent_failure(alphas, aud.perf_curve(run, uses_auroc),
                                              aud.TAU, aud.PERSISTENCE)
                if not f["sustained"]:
                    continue
                conf += 1
                a_star = alphas[f["idx"]]
                if onsets[i] is not None and onsets[i] < a_star:
                    cov += 1
                    leads.append(a_star - onsets[i])
    finally:
        cal.FPR = saved
    return conf, cov, leads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=250)
    ap.add_argument("--candidates", default="0.002,0.004,0.006,0.008,0.01")
    args = ap.parse_args()
    data = aud.load(args.data)
    cands = [float(x) for x in args.candidates.split(",")]

    # baseline: the published scheme, measured identically
    bconf, bcov, bleads = coverage("pooled-LORO", data, 0.01)
    bfar = np.mean([far.family_far("pooled-LORO", r, a, m, 0.01, args.surrogates)[0]
                    for _, (r, a, _, m) in data.items()])
    print(f"BASELINE  pooled-LORO @ nominal 0.01:  FAR={bfar:.4f}  "
          f"coverage {bcov}/{bconf} = {bcov/bconf:.3f}  "
          f"median lead {np.median(bleads):.3f}\n")

    print(f"{'nominal':>9}{'znorm FAR':>12}{'vs baseline':>13}"
          f"{'coverage':>14}{'median lead':>13}")
    rows = []
    for c in cands:
        f_, _ = np.mean([far.family_far("znorm-LORO", r, a, m, c, args.surrogates)[0]
                         for _, (r, a, _, m) in data.items()]), None
        conf, cov, leads = coverage("znorm-LORO", data, c)
        ml = f"{np.median(leads):.3f}" if leads else "--"
        print(f"{c:>9.4f}{f_:>12.4f}{f_/bfar:>12.2f}x"
              f"{f'{cov}/{conf} = {cov/conf:.3f}':>14}{ml:>13}", flush=True)
        rows.append((c, f_, cov, conf, leads))

    best = min(rows, key=lambda r: abs(r[1] - bfar))
    c, f_, cov, conf, leads = best
    print(f"\nMATCHED OPERATING POINT: nominal {c} gives znorm FAR={f_:.4f} "
          f"vs baseline {bfar:.4f}")
    print(f"  znorm-LORO at matched FAR : {cov}/{conf} = {cov/conf:.3f}"
          f"  median lead {np.median(leads):.3f}" if leads else "")
    print(f"  pooled-LORO (published)   : {bcov}/{bconf} = {bcov/bconf:.3f}"
          f"  median lead {np.median(bleads):.3f}")
    if conf and bconf:
        print(f"\n  coverage ratio at matched specificity: "
              f"{(cov/conf)/(bcov/bconf):.2f}x")
    print("\nOnly the MATCHED row may be quoted against the published 11/19.")


if __name__ == "__main__":
    main()
