"""VOID -- DO NOT CITE. Computed the Shell at per-detector nominal 0.01. Table 2
and every Shell figure in the manuscript use 0.05, so this measured an operating
point that appears nowhere in the paper. Superseded by
analysis_matched_uncertainty.py, which computes both rules at their correct
nominal rates through the one code path that reproduces Table 2. Retained only as
a record of the error.

How precise is the false-alarm estimate, and is 0.0105 > 0.0099 a real ordering?

WHY. On a threshold verified to be IDENTICAL (pinned to the nominal pool's
maximum for every per-detector target below ~0.0063 = 1/160), the family's
achieved rate came out 0.0069 at 250 surrogates and 0.0105 at 400. Those estimate
the same quantity, so the gap is estimator noise, not a difference in operating
point. That matters because Section 5.5.2's matched comparison would otherwise
report 0.0105 against the Shell's 0.0099 as though the third decimal were
meaningful, and would claim an ordering the data may not support.

This measures both quantities at 2000 surrogates, and reports the per-run spread
so the uncertainty is visible rather than asserted. It does NOT replace Table 2,
which stays at 400 surrogates for every row; it tells us how many decimal places
Section 5.5.2 is entitled to quote.

Family at per-detector 0.006 (the re-matched point, threshold pinned).
Shell at per-detector 0.01 (its published setting).

usage: python3 analysis_far_precision.py --data <npz dir> [--surrogates 2000]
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


def per_experiment(data, fpr, n_surr, key):
    out = {}
    for name, (runs, alphas, _, _) in data.items():
        r = t2.rates(runs, alphas, fpr, n_surr, loro=True)[key]
        out[name] = float(r)
        print(f"    {name:<26}{float(r):.5f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=2000)
    args = ap.parse_args()
    data = aud.load(args.data)
    n = args.surrogates

    print(f"False-alarm precision check, {n} surrogates, LORO\n")

    print("  Representation family, per-detector nominal 0.006 (pinned threshold)")
    fam = per_experiment(data, 0.006, n, "SingleFamilyRepresentation")
    fv = np.array(list(fam.values()))
    print(f"    {'MEAN':<26}{fv.mean():.5f}   range {fv.min():.5f}-{fv.max():.5f}\n")

    print("  Safety Shell, per-detector nominal 0.01 (published setting)")
    sh = per_experiment(data, 0.01, n, "SafetyShell")
    sv = np.array(list(sh.values()))
    print(f"    {'MEAN':<26}{sv.mean():.5f}   range {sv.min():.5f}-{sv.max():.5f}\n")

    print("=" * 62)
    print(f"  family {fv.mean():.5f}   shell {sv.mean():.5f}   "
          f"difference {fv.mean() - sv.mean():+.5f}")
    print(f"  at 400 surrogates these were 0.01050 and 0.00990 "
          f"(difference +0.00060)")
    print("=" * 62)
    print("\nIf the difference is within the spread across experiments, Section")
    print("5.5.2 should quote both rates as 0.010 and claim equivalence, not an")
    print("ordering. Reporting four decimals would assert precision the")
    print("surrogate estimate does not have.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
