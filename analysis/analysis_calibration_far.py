"""False-alarm rate of each calibration scheme.

WHY THIS IS MANDATORY. analysis_calibration_schemes.py found single-family
coverage of 0.579 (pooled-LORO, published), 0.737 (arch-LORO) and 0.947
(znorm-LORO) at the SAME NOMINAL per-detector rate. A nominal rate is not an
achieved rate. Normalising scores, or shrinking the calibration pool, changes
the score distribution and therefore the actual false-alarm rate -- and the
observed thresholds already hint at it: arch-LORO's thresholds sit well below
pooled-LORO's, so it fires more readily, which buys coverage AND false alarms.

Comparing coverage across schemes at unmatched specificity would repeat exactly
the error the paper's own matched-specificity audit exists to expose. So the
achieved FAR of each scheme must be measured before any coverage number from
that script is reported.

Uses the study's own false_alarm_rate_analysis and its joint
dependence-preserving surrogates, tracking SingleFamilyRepresentation -- the
OR-combined representation family, which is the quantity the audit matches on.

usage: python3 analysis_calibration_far.py --data <npz dir> [--surrogates 300]
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_p = os.path.join(HERE, "matched_specificity_audit.py")
_spec = importlib.util.spec_from_file_location("aud", _p)
aud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aud)

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_population_threshold, false_alarm_rate_analysis,
)

BASELINE_FRAC = 0.4
OTHER = {"msp": "msp_matrix", "setsize": "setsize_matrix"}


def sig(run, key):
    return np.asarray(run[key], float).mean(axis=1)


def znorm(v):
    n = max(2, int(len(v) * BASELINE_FRAC))
    mu, sd = np.nanmean(v[:n]), np.nanstd(v[:n])
    return (v - mu) / sd if sd > 0 else v - mu


def pool_idx(scheme, runs, meta, ho):
    if scheme == "arch-LORO":
        return [j for j in range(len(runs)) if j != ho and meta[j][0] == meta[ho][0]]
    return [j for j in range(len(runs)) if j != ho]


def family_far(scheme, runs, alphas, meta, fpr, n_surr, seed=0):
    rates = []
    z = scheme == "znorm-LORO"
    for ho in range(len(runs)):
        idx = pool_idx(scheme, runs, meta, ho)
        other = [runs[j] for j in idx]

        pools = {}
        for k, pk in aud.POOL_KEY.items():
            pools[pk] = [znorm(sig(r, k)) if z else sig(r, k) for r in other]
        pools["ac1"] = [aud.ac1_series(r) for r in other]
        for pk, k in OTHER.items():
            pools[pk] = [sig(r, k) for r in other]

        thr = {aud.THR_KEY[pk]: calibrate_population_threshold(
                   pools[pk], persistence=aud.PERSISTENCE, nominal_fpr=fpr,
                   serial_dependence=False)
               for pk in aud.POOL_KEY.values()}

        r = runs[ho]
        signals = {"ac1": aud.ac1_series(r),
                   "setsize": sig(r, "setsize_matrix"),
                   "msp": sig(r, "msp_matrix")}
        for k, pk in aud.POOL_KEY.items():
            signals[pk] = znorm(sig(r, k)) if z else sig(r, k)

        res = false_alarm_rate_analysis(
            alphas, signals, n_surrogates=n_surr, seed=seed,
            persistence=aud.PERSISTENCE, nominal_fpr=fpr,
            calibrated_thresholds=thr, signal_pools=pools)
        rates.append(res["SingleFamilyRepresentation"])
    return float(np.mean(rates)), rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=300)
    ap.add_argument("--fpr", type=float, default=0.01)
    args = ap.parse_args()
    data = aud.load(args.data)
    schemes = ["pooled-LORO", "arch-LORO", "znorm-LORO"]

    print(f"Achieved family-level FAR at per-detector nominal rate "
          f"{args.fpr}, {args.surrogates} surrogates")
    print("The published matched operating point is an overall FAR of 0.02.\n")
    print(f"{'experiment':<24}" + "".join(f"{s:>18}" for s in schemes))
    totals = {s: [] for s in schemes}
    for name, (runs, alphas, _, meta) in data.items():
        cells = []
        for s in schemes:
            m, per = family_far(s, runs, alphas, meta, args.fpr, args.surrogates)
            totals[s].append(m)
            cells.append(f"{m:.4f}")
        print(f"{name:<24}" + "".join(f"{c:>18}" for c in cells))
        sys.stdout.flush()
    print()
    print(f"{'MEAN across experiments':<24}"
          + "".join(f"{np.mean(totals[s]):>18.4f}" for s in schemes))
    print()
    base = np.mean(totals["pooled-LORO"])
    for s in schemes:
        m = np.mean(totals[s])
        print(f"  {s:<14} FAR={m:.4f}   {m/base:.2f}x the published scheme's rate")
    print("\nIf a scheme's FAR exceeds the published scheme's, its higher coverage")
    print("is bought with specificity and the two are NOT comparable. In that case")
    print("the scheme must be recalibrated down to a matched FAR before its")
    print("coverage can be quoted against 11/19.")


if __name__ == "__main__":
    main()
