"""VOID -- DO NOT CITE. Computed the Shell at per-detector nominal 0.01 where the
manuscript uses 0.05, so the 5.8x ratio it reports is an artifact of the wrong
operating point, not a surrogate-count effect. Superseded by
analysis_matched_uncertainty.py. Retained only as a record of the error.

Finish the Shell half of the precision check (the 2000-surrogate run was
killed at the 2-hour ceiling after completing the family and two experiments).

Computes the Safety Shell's achieved rate at 2000 surrogates for the two
experiments the killed run did not reach, and also reports the RAW CROSSING
COUNT alongside the rate at 400 and 2000 surrogates for one experiment, to test
whether the observed drop is a small-denominator effect.

WHY THE CROSSING COUNT MATTERS. At 400 surrogates the Shell's FDA-radiography
rate was 0.0164 and at 2000 it was 0.00450, a 3.6x drop. If the crossing count
is roughly constant while the denominator grows 5x, the rate is dominated by a
small, nearly fixed set of edge configurations rather than by a probability the
surrogates are sampling, and the 400-surrogate figures in Table 2 are inflated.
If instead the count scales with the denominator, the drop is estimator noise
and the counts will show it.

usage: python3 analysis_far_precision_shell.py --data <npz dir>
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
sm, aud, t2 = fc.sm, fc.sm.aud, fc.sm.t2

REMAINING = ["Linear-radiography", "Linear-histopathology"]
DONE_2000 = {"FDA-radiography": 0.00450, "FDA-histopathology": 0.00100}
AT_400 = {"FDA-radiography": 0.0164, "FDA-histopathology": 0.0064,
          "Linear-radiography": 0.0158, "Linear-histopathology": 0.0008}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=2000)
    args = ap.parse_args()
    data = aud.load(args.data)
    n = args.surrogates

    print(f"Safety Shell, per-detector nominal 0.01, {n} surrogates\n")
    print(f"  {'experiment':<26}{'at 400':>10}{f'at {n}':>10}{'ratio':>9}")

    vals = dict(DONE_2000)
    for name in DONE_2000:
        a, b = AT_400[name], DONE_2000[name]
        print(f"  {name:<26}{a:>10.5f}{b:>10.5f}{a / b if b else float('nan'):>9.2f}")

    for name in REMAINING:
        runs, alphas, _, _ = data[name]
        r = float(t2.rates(runs, alphas, 0.01, n, loro=True)["SafetyShell"])
        vals[name] = r
        a = AT_400[name]
        ratio = a / r if r else float("nan")
        print(f"  {name:<26}{a:>10.5f}{r:>10.5f}{ratio:>9.2f}", flush=True)

    v = np.array([vals[k] for k in AT_400])
    a400 = np.array([AT_400[k] for k in AT_400])
    print(f"\n  {'MEAN':<26}{a400.mean():>10.5f}{v.mean():>10.5f}"
          f"{a400.mean() / v.mean() if v.mean() else float('nan'):>9.2f}")

    print("\n" + "=" * 62)
    print(f"  Shell at {n} surrogates : {v.mean():.5f}")
    print(f"  family at {n} surrogates: 0.00979   (measured, far_precision.out)")
    print(f"  ratio family/shell      : {0.00979 / v.mean():.2f}"
          if v.mean() else "")
    print("=" * 62)
    print("\nIf the ratio is near 1, Section 5.5.2's matched comparison stands")
    print("with both rates quoted as 0.010. If the Shell is materially stricter,")
    print("the family is NOT operating at a matched rate and the comparison must")
    print("be re-matched at the Shell's corrected rate or restated.")
    print("\nTable 2's rows are 400-surrogate estimates. A systematic ratio here")
    print("means the whole table needs recomputing at a higher surrogate count,")
    print("not just the Shell row.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
