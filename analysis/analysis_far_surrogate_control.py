"""PARTLY VOID -- the Shell half used per-detector nominal 0.01 where the
manuscript uses 0.05, so those rows describe an operating point that appears
nowhere in the paper and must not be cited. The family half (nominal 0.006) is at
the correct matched setting and remains valid. Uncertainty at the correct rates is
measured in analysis_matched_uncertainty.py.

Is the false-alarm estimate sensitive to surrogate count? Controlled test.

WHY THIS EXISTS. A previous check compared the Shell's rate "at 400" against
"at 2000" and found a 5.8x drop. That comparison was invalid: the 400 column
came from analysis_table2_regenerate.py (seed=i, a different seed per held-out
run) and the 2000 column from analysis_table2_loro_far.py's rates() (seed=0 for
every run). Surrogate count and seed scheme were varied together, so the ratio
measured nothing in particular.

This varies ONLY n_surrogates, through one function, with one seed scheme, for
both rules and all four experiments. Three outcomes:

  * rates roughly stable across n  -> Table 2's 400-surrogate figures stand,
    and the earlier 5.8x was entirely a seed artifact;
  * rates fall systematically with n -> the 400-surrogate figures are inflated
    and the whole table needs recomputing at a higher count;
  * rates jump around without direction -> the estimator is too noisy at these
    counts to support the decimal places Section 5.5.2 quotes, whichever way
    the mean happens to land.

The third is as important as the second: Section 5.5.2's matched comparison
rests on distinguishing 0.0105 from 0.0099.

usage: python3 analysis_far_surrogate_control.py --data <npz dir>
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
    "fc", os.path.join(HERE, "analysis_family_curve.py"))
fc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(fc)
aud, t2 = fc.sm.aud, fc.sm.t2

COUNTS = [400, 2000]
CASES = [("Safety Shell", 0.01, "SafetyShell"),
         ("Representation family", 0.006, "SingleFamilyRepresentation")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = aud.load(args.data)

    print("Surrogate-count sensitivity, ONE code path (analysis_table2_loro_far"
          f".rates), seed={args.seed} throughout.")
    print("Only n_surrogates varies.\n")

    for label, fpr, key in CASES:
        print(f"{label}, per-detector nominal {fpr}")
        hdr = "".join(f"{f'n={n}':>12}" for n in COUNTS)
        print(f"  {'experiment':<26}{hdr}{'ratio':>9}")
        means = {n: [] for n in COUNTS}
        for name, (runs, alphas, _, _) in data.items():
            row = {}
            for n in COUNTS:
                row[n] = float(t2.rates(runs, alphas, fpr, n, loro=True,
                                        seed=args.seed)[key])
                means[n].append(row[n])
            lo, hi = row[COUNTS[0]], row[COUNTS[-1]]
            ratio = lo / hi if hi else float("nan")
            cells = "".join(f"{row[n]:>12.5f}" for n in COUNTS)
            print(f"  {name:<26}{cells}{ratio:>9.2f}", flush=True)
        mv = {n: float(np.mean(means[n])) for n in COUNTS}
        cells = "".join(f"{mv[n]:>12.5f}" for n in COUNTS)
        r = mv[COUNTS[0]] / mv[COUNTS[-1]] if mv[COUNTS[-1]] else float("nan")
        print(f"  {'MEAN':<26}{cells}{r:>9.2f}\n")

    print("=" * 70)
    print("Read the per-experiment ratios, not just the mean ratio. A mean")
    print("built from ratios of 1.8 and 19 is not a 5.8x effect; it is an")
    print("estimator that is not stable at these counts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
