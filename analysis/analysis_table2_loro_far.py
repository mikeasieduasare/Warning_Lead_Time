"""R3#5: Table 2's per-detector false-alarm rates, recomputed under LORO.

THE REVIEWER'S POINT. R3 observes that the Safety Shell's false-alarm rate (0.02,
LORO-calibrated) is not comparable to Table 2's per-detector rates, which come
from pooled calibration. The code confirms the objection exactly. In
enhanced_ews_pipeline.analyze_experiment_posthoc:

    # `thr` above (pooled across all runs, including each run's own data)
    # remains the threshold used for the false-alarm surrogate analysis below

So the primary Warning Lead Time result is LORO-calibrated while Table 2 is not.
The two numbers sit in the same paper and a reader cannot compare them. R3 is
right, and the fix is to recompute Table 2 at the same operating point.

WHAT THIS DOES. For every experiment and every held-out run, it calibrates each
detector two ways on the same data with the same surrogates and seed --

    pooled : threshold from ALL runs, including the held-out run itself
    LORO   : threshold from the other runs only

-- then measures each detector's false-alarm rate with the study's own
false_alarm_rate_analysis and its joint dependence-preserving surrogates. Only
the calibration differs, so the difference between the two columns is the
calibration effect and nothing else.

AC1 is calibrated with serial_dependence=True and the representation and
uncertainty detectors with False, mirroring `detector_specs` in the pipeline
(AC1 is itself an autocorrelation statistic). Getting this wrong was the cause of
an earlier Shell warned-set mismatch, so it is asserted rather than assumed.

usage: python3 analysis_table2_loro_far.py --data <npz dir> [--surrogates 250]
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

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_population_threshold, false_alarm_rate_analysis,
)

# (threshold key, signal key, npz key, serial_dependence) -- mirrors
# enhanced_ews_pipeline.detector_specs
SPECS = [
    ("Mahalanobis", "mahalanobis", "mahalanobis_matrix", False),
    ("Energy",      "energy",      "energy_matrix",      False),
    ("MCDropout",   "mc_dropout",  "mc_dropout_var_matrix", False),
    ("AC1",         "ac1",         None,                 True),
]
REPORT = ["AC1", "Mahalanobis", "Energy", "MCDropout",
          "SingleFamilyRepresentation", "SafetyShell"]


def series(run, npz_key):
    if npz_key is None:
        return np.asarray(aud.ac1_series(run), float)
    return np.asarray(run[npz_key], float).mean(axis=1)


def rates(runs, alphas, fpr, n_surr, loro, seed=0):
    """Mean per-detector FAR across held-out runs, pooled or LORO thresholds."""
    acc = {}
    for ho in range(len(runs)):
        idx = [j for j in range(len(runs)) if j != ho] if loro else list(range(len(runs)))
        thr = {}
        for tkey, _, npz_key, sdep in SPECS:
            pool = [series(runs[j], npz_key) for j in idx]
            t = calibrate_population_threshold(
                pool, persistence=aud.PERSISTENCE, nominal_fpr=fpr,
                serial_dependence=sdep)
            thr[tkey] = t

        r = runs[ho]
        signals = {"ac1": series(r, None),
                   "setsize": series(r, "setsize_matrix"),
                   "msp": series(r, "msp_matrix"),
                   "energy": series(r, "energy_matrix"),
                   "mahalanobis": series(r, "mahalanobis_matrix"),
                   "mc_dropout": series(r, "mc_dropout_var_matrix")}
        pools = {sk: [series(runs[j], nk) for j in idx] for _, sk, nk, _ in SPECS}
        pools["setsize"] = [series(runs[j], "setsize_matrix") for j in idx]
        pools["msp"] = [series(runs[j], "msp_matrix") for j in idx]

        res = false_alarm_rate_analysis(
            alphas, signals, n_surrogates=n_surr, seed=seed,
            persistence=aud.PERSISTENCE, nominal_fpr=fpr,
            calibrated_thresholds=thr, signal_pools=pools)
        for k, v in res.items():
            acc.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=250)
    ap.add_argument("--fpr", type=float, default=0.01)
    args = ap.parse_args()
    data = aud.load(args.data)

    assert [s[0] for s in SPECS if s[3]] == ["AC1"], \
        "serial_dependence must be True for AC1 only"

    print("Table 2 per-detector false-alarm rates: POOLED (as published) vs LORO")
    print(f"  per-detector nominal rate {args.fpr}, {args.surrogates} surrogates,")
    print("  identical surrogates and seed on both sides; only calibration differs.\n")

    tot = {"pooled": {}, "loro": {}}
    for name, (runs, alphas, _, _) in data.items():
        p = rates(runs, alphas, args.fpr, args.surrogates, loro=False)
        l = rates(runs, alphas, args.fpr, args.surrogates, loro=True)
        print(f"{name}")
        print(f"  {'detector':<30}{'pooled':>10}{'LORO':>10}{'change':>11}")
        for k in REPORT:
            if k not in p:
                continue
            d = l[k] - p[k]
            print(f"  {k:<30}{p[k]:>10.4f}{l[k]:>10.4f}{d:>+11.4f}")
            tot["pooled"].setdefault(k, []).append(p[k])
            tot["loro"].setdefault(k, []).append(l[k])
        print()
        sys.stdout.flush()

    print("=" * 63)
    print(f"  {'MEAN across experiments':<30}{'pooled':>10}{'LORO':>10}{'change':>11}")
    for k in REPORT:
        if k not in tot["pooled"]:
            continue
        p, l = np.mean(tot["pooled"][k]), np.mean(tot["loro"][k])
        print(f"  {k:<30}{p:>10.4f}{l:>10.4f}{l - p:>+11.4f}")
    print("=" * 63)
    print("\nThe LORO column is the one comparable to the Shell's LORO rate.")
    print("Report it as Table 2, and state which calibration each number uses.")


if __name__ == "__main__":
    main()
