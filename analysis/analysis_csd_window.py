"""CSD precursor audit across window lengths, restricted to confirmed failures.

WHY THIS EXISTS. analysis_grid_and_window.py reported the CSD column as 19/36,
19/32, 10/24. Those denominators are every evaluable run, including censored
runs, for which the pipeline's csd_precollapse_slope_audit falls back to the
whole trajectory. The manuscript's "10 of 19" is computed over the 19 CONFIRMED
failures only, the only runs for which a pre-failure window is defined. The
record carried corrected figures (10/19, 11/15, 3/7) with no output log behind
them. This script produces that log.

Answers R1#11 ("Is a five-point window enough? Check if bigger windows change
red-flag behaviour") and supports the CSD demotion (R1#12, R2#7, R3#4, R4#3).

Method: for each run with a sustained failure at tau = 0.70 (persistence 2,
the study's own detect_persistent_failure), call the pipeline's own
csd_precollapse_slope_audit with the given window and that run's alpha*. A run
is evaluable if at least 4 non-NaN pre-failure AC1 points remain. Report the
positive fraction over evaluable confirmed failures, a two-sided exact binomial
test against 0.5, and a Clopper-Pearson 95% interval.

GATES (abort on failure): 19 confirmed failures; window 5 returns exactly
10 of 19, the published figure.

usage: python3 analysis_csd_window.py --data <npz dir>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_s = importlib.util.spec_from_file_location(
    "gw", os.path.join(HERE, "analysis_grid_and_window.py"))
gw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gw)
aud = gw.aud

from enhanced_ews_pipeline import (  # noqa: E402
    detect_persistent_failure, csd_precollapse_slope_audit,
)


def confirmed_runs(data_dir):
    out = []
    for name, pre, is_auc in gw.EXPERIMENTS:
        raw = gw.load_by_arch(data_dir, pre)
        for arch in gw.ARCHS:
            for k, r in enumerate(raw[arch]):
                alphas = np.asarray(r["alphas"], float)
                curve = aud.perf_curve(r, is_auc)
                f = detect_persistent_failure(alphas, curve, gw.TAU,
                                              aud.PERSISTENCE)
                if f["sustained"]:
                    out.append((name, arch, k, r, float(alphas[f["idx"]])))
    return out


def audit(runs, window):
    pos = ev = 0
    for _, _, _, r, astar in runs:
        res = csd_precollapse_slope_audit(r["entropy_matrix"], r["alphas"],
                                          astar, window=window)
        if res["evaluable"]:
            ev += 1
            pos += bool(res["rises_before_failure"])
    return pos, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    runs = confirmed_runs(args.data)
    print(f"confirmed failures at tau={gw.TAU}: {len(runs)}")
    if len(runs) != 19:
        print("GATE FAILED: expected 19 confirmed failures. Aborting.")
        return 1

    p5, e5 = audit(runs, 5)
    print(f"window 5 reproduces: {p5}/{e5} (published 10/19)")
    if (p5, e5) != (10, 19):
        print("GATE FAILED: window 5 does not reproduce 10 of 19. Aborting.")
        return 1
    print("GATES PASSED\n")

    print(f"{'window':>7}{'positive/evaluable':>21}{'fraction':>10}"
          f"{'exact p':>10}{'95% CI (Clopper-Pearson)':>27}")
    for w in (5, 7, 9):
        p, e = audit(runs, w)
        bt = binomtest(p, e, 0.5)
        ci = bt.proportion_ci(confidence_level=0.95, method="exact")
        print(f"{w:>7}{f'{p}/{e}':>21}{p / e:>10.3f}{bt.pvalue:>10.4f}"
              f"{f'[{ci.low:.3f}, {ci.high:.3f}]':>27}")
    print("\nDenominator = confirmed failures with >= 4 valid pre-failure AC1")
    print("points. Longer windows add leading NaNs, so fewer failures remain")
    print("evaluable; the shrinking denominator is part of the result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
