"""VOID -- DO NOT CITE. Measured the Shell at per-detector nominal 0.01 where the
manuscript uses 0.05, so its spread describes an operating point that appears
nowhere in the paper. The method (vary only the seed; the spread is the
estimator's uncertainty) was sound and is reused, at the correct nominal rates,
in analysis_matched_uncertainty.py. Retained only as a record of the error.

How much does the false-alarm estimate move when only the seed changes?

THE QUESTION THIS DECIDES. Table 2 reports the Shell at 0.0099 and Section
5.5.2's re-matched family point at 0.0105, both from 400 surrogates. The section
distinguishes them in the third decimal. That is only legitimate if the estimator
is stable to the third decimal at n=400.

Changing the seed changes nothing about the rule, the thresholds, the data or the
operating point. It redraws the surrogates. So the spread across seeds IS the
estimator's uncertainty at that surrogate count, measured rather than assumed
from a Poisson argument that the joint dependence-preserving surrogates do not
satisfy.

If the across-seed spread is comparable to or larger than 0.0006 (the
0.0105-vs-0.0099 gap), then no comparison in the third decimal is supportable and
both rates belong in the manuscript as 0.010.

Shell at per-detector 0.01 (its published setting), four experiments, seeds 1-4.
Seed 0 comes from analysis_far_surrogate_control.py, same code path, so the five
are directly poolable.

usage: python3 analysis_far_seed_spread.py --data <npz dir>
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

SEEDS = [1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=400)
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--key", default="SafetyShell")
    args = ap.parse_args()
    data = aud.load(args.data)

    print(f"{args.key} at per-detector {args.fpr}, {args.surrogates} surrogates.")
    print("Only the surrogate seed varies. Spread across seeds = estimator")
    print("uncertainty at this surrogate count.\n")

    hdr = "".join(f"{f'seed {s}':>11}" for s in SEEDS)
    print(f"  {'experiment':<26}{hdr}")

    per_seed = {s: [] for s in SEEDS}
    for name, (runs, alphas, _, _) in data.items():
        row = {}
        for s in SEEDS:
            row[s] = float(t2.rates(runs, alphas, args.fpr, args.surrogates,
                                    loro=True, seed=s)[args.key])
            per_seed[s].append(row[s])
        cells = "".join(f"{row[s]:>11.5f}" for s in SEEDS)
        print(f"  {name:<26}{cells}", flush=True)

    means = np.array([float(np.mean(per_seed[s])) for s in SEEDS])
    cells = "".join(f"{m:>11.5f}" for m in means)
    print(f"  {'MEAN':<26}{cells}")

    print("\n" + "=" * 70)
    print(f"  across-seed mean   : {means.mean():.5f}")
    print(f"  across-seed sd     : {means.std(ddof=1):.5f}")
    print(f"  across-seed range  : {means.min():.5f} to {means.max():.5f}"
          f"  (spread {means.max() - means.min():.5f})")
    print(f"  gap to be resolved : 0.00060  (0.0105 family vs 0.0099 shell)")
    print("=" * 70)
    print("\nIf the spread exceeds 0.00060, Section 5.5.2 cannot claim an")
    print("ordering between the two rates, and Table 2 should not print four")
    print("decimal places for cells of this magnitude.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
