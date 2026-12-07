"""Uncertainty of the two rates Section 5.5.2's matched comparison rests on.

WHAT WENT WRONG BEFORE. Three earlier precision checks computed the Shell at a
per-detector nominal rate of 0.01, carried over from the audit's alpha_rep
candidate search. Table 2 and every Shell figure in the manuscript use 0.05.
Those checks therefore measured a different operating point and are void. The
"6x discrepancy between code paths" they appeared to show was this mistake.
Verified: at nominal 0.05 the regenerate path returns 0.01639 for
FDA-radiography, matching table2_regenerated.out's 0.0164 exactly, so Table 2
reproduces and needs no recomputation.

THE REMAINING, REAL PROBLEM. The two sides of the matched comparison come from
different code paths:

  * Shell 0.0099  -- analysis_table2_regenerate.py, seed=i, nominal 0.05
  * family 0.0105 -- analysis_table2_loro_far.rates via family_curve, seed=0,
                     nominal 0.006

The differing nominal rates are correct and intended: the audit re-thresholds
the family to match the Shell, so the two rules sit at different nominal
settings by design. The differing code paths are not intended, and the paths do
not agree: at nominal 0.05 they give 0.0164 against 0.0236 for the same cell.

This computes BOTH rates through the single path that reproduces Table 2, at
n=400, with the surrogate seed varied so the spread is measured rather than
assumed. Section 5.5.2 distinguishes the two rates in the third decimal; that is
legitimate only if the spread is well under the gap between them.

usage: python3 analysis_matched_uncertainty.py --data <npz dir>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(nm, path):
    s = importlib.util.spec_from_file_location(nm, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


fc = _load("fc", "analysis_family_curve.py")
rg = _load("rg", "analysis_table2_regenerate.py")
aud = fc.sm.aud

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_leave_one_out_thresholds, false_alarm_rate_analysis,
)

OFFSETS = [0, 100, 200, 300]
CASES = [("Safety Shell", 0.05, "SafetyShell"),
         ("Representation family (matched)", 0.006, "SingleFamilyRepresentation")]


def experiment_rates(runs, alphas, fpr, n_surr, offset):
    """rg.experiment_rates with the per-run seed shifted by `offset`.

    rg uses seed=i for held-out run i. Adding a constant keeps the per-run
    variation that produced Table 2 while redrawing every surrogate set, so the
    spread across offsets is estimator uncertainty at this surrogate count.
    """
    loro = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr)
    acc = {}
    for i, run in enumerate(runs):
        others = [j for j in range(len(runs)) if j != i]
        pools, signals = {}, {}
        for spec in rg.SPECS:
            name, key = spec[0], spec[1]
            sk = rg.SIGNAL_KEY[name]
            pools[sk] = [rg.series(runs[j], key) for j in others]
            signals[sk] = rg.series(run, key)
        far = false_alarm_rate_analysis(
            alphas, signals, n_surrogates=n_surr, seed=i + offset,
            persistence=aud.PERSISTENCE, nominal_fpr=fpr,
            calibrated_thresholds=loro[i], signal_pools=pools)
        for k, v in far.items():
            acc.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=400)
    args = ap.parse_args()
    data = aud.load(args.data)

    print(f"Both rates via analysis_table2_regenerate.py, n={args.surrogates},")
    print("surrogate seed varied by a constant offset. Spread = uncertainty.\n")

    summary = {}
    for label, fpr, key in CASES:
        print(f"{label}, per-detector nominal {fpr}")
        hdr = "".join(f"{f'+{o}':>11}" for o in OFFSETS)
        print(f"  {'experiment':<26}{hdr}")
        per = {o: [] for o in OFFSETS}
        for name, (runs, alphas, _, _) in data.items():
            row = {}
            for o in OFFSETS:
                row[o] = experiment_rates(runs, alphas, fpr,
                                          args.surrogates, o)[key]
                per[o].append(row[o])
            cells = "".join(f"{row[o]:>11.5f}" for o in OFFSETS)
            print(f"  {name:<26}{cells}", flush=True)
        means = np.array([float(np.mean(per[o])) for o in OFFSETS])
        cells = "".join(f"{m:>11.5f}" for m in means)
        print(f"  {'MEAN':<26}{cells}")
        print(f"    mean {means.mean():.5f}  sd {means.std(ddof=1):.5f}"
              f"  range {means.min():.5f}-{means.max():.5f}\n")
        summary[label] = means

    sh = summary["Safety Shell"]
    fa = summary["Representation family (matched)"]
    gap = fa.mean() - sh.mean()
    noise = float(np.hypot(sh.std(ddof=1), fa.std(ddof=1)))
    print("=" * 70)
    print(f"  Shell  {sh.mean():.5f} +/- {sh.std(ddof=1):.5f}")
    print(f"  family {fa.mean():.5f} +/- {fa.std(ddof=1):.5f}")
    print(f"  gap {gap:+.5f}   combined sd {noise:.5f}   "
          f"gap/sd {abs(gap) / noise if noise else float('nan'):.2f}")
    print("=" * 70)
    print("\ngap/sd well above ~2 : the rates are distinguishable and Section")
    print("5.5.2 may state which is stricter.")
    print("gap/sd at or below ~2: quote both as a single rounded rate and claim")
    print("equivalence. No third-decimal ordering anywhere in the section.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
