"""Family coverage computed at the PRIMARY-ANALYSIS thresholds (16 Nov 2026).

calibrate_population_threshold is itself a Monte Carlo estimate (400
surrogates, seeded). The primary analysis and Table 2 call it through
calibrate_leave_one_out_thresholds with seed = i for held-out run i; the
matched-specificity audit (matched_specificity_audit.family_onset) and every
script built on it call it with the default seed = 0 for every run. Thresholds
therefore differ in some folds, most where they sit near the pool maximum.

Consequence: the matched point's coverage (11/19, audit path, seed 0) and its
false-alarm rate (0.0106, Table 2 path, seed i) described two threshold
realizations. This recomputes coverage, containment, paired table, McNemar and
leads at the seed-i thresholds, so coverage and false-alarm rate describe ONE
detector.

GATE: at per-detector 0.05 the family coverage must equal the primary analysis's
published 13/19 (Table 3), which is computed with these same thresholds.

usage: python3 analysis_coverage_primary_thresholds.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rg = _load("rg", "analysis_table2_regenerate.py")
fc = _load("fc", "analysis_family_curve.py")
aud = fc.sm.aud
from enhanced_ews_pipeline import (calibrate_leave_one_out_thresholds,
                                   apply_onset_threshold, detect_persistent_failure)
REP = [("Mahalanobis", "mahalanobis_matrix"), ("Energy", "energy_matrix"),
       ("MCDropout", "mc_dropout_var_matrix")]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) * 0.5 ** n)


def family(data, fpr):
    warned, leads, zero, conf = {}, [], [], 0
    for name, (runs, alphas, ua, meta) in data.items():
        loro = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr)
        for i, r in enumerate(runs):
            f = detect_persistent_failure(alphas, aud.perf_curve(r, ua), aud.TAU, aud.PERSISTENCE)
            if not f["sustained"]:
                continue
            conf += 1; a_star = float(alphas[f["idx"]]); best = None
            for det, key in REP:
                o = apply_onset_threshold(alphas, rg.series(r, key), loro[i][det], persistence=aud.PERSISTENCE)
                if o["detection_method"] == "calibrated_threshold_crossing":
                    a = float(o["alpha_ews"])
                    best = a if best is None else min(best, a)
            if best is not None and best < a_star:
                key_ = (name, meta[i][0], meta[i][1]); warned[key_] = a_star - best
                (zero if best == 0 else leads).append(a_star - best)
    return conf, warned, leads, zero


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); args = ap.parse_args()
    data = aud.load(args.data)
    c5, w5, _, _ = family(data, 0.05)
    print(f"GATE  per-detector 0.05: {len(w5)}/{c5} (primary analysis, Table 3: 13/19)  "
          f"{'PASSED' if (len(w5), c5) == (13, 19) else 'FAILED'}")
    if (len(w5), c5) != (13, 19):
        return 1
    shell = {tuple(x) for x in aud.SHELL_WARNED}
    for fpr in (0.006, 0.007, 0.008, 0.009, 0.010):
        c, w, leads, zero = family(data, fpr)
        ws = set(w); both = len(ws & shell); b = len(ws - shell); cc = len(shell - ws)
        print(f"\nper-detector {fpr}: family {len(w)}/{c}; Shell subset {shell <= ws}; "
              f"paired {both}/{cc}/{b}/{c-both-b-cc} (both/Shell-only/family-only/neither); "
              f"McNemar p {mcnemar(b, cc):.4f}")
        if leads:
            print(f"   leads excl. alpha=0 onset: n={len(leads)} median {np.median(leads):.3f} "
                  f"mean {np.mean(leads):.3f} range {min(leads):.3f}-{max(leads):.3f}; alpha=0 onsets {len(zero)}")
        for k in sorted(shell):
            print(f"   shared {k}: family lead {w.get(k)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
