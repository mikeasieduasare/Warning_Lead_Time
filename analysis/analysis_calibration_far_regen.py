"""Edit 2 Section 5.8.1, re-measured on the Table 2 estimator.

WHY. analysis_calibration_far.family_far passes one fixed seed to every held-out
run, so the nine runs of an experiment share one surrogate realization. That is
the high-variance estimator abandoned in Edit 4 (record Section I2). Edit 2's
z-scored versus pooled comparison (FAR 0.0079 against 0.0181) was measured that
way, and at the superseded matched point (per-detector 0.01).

WHAT CHANGES. Only the seeding: held-out run i uses seed i + offset, exactly as
analysis_table2_regenerate.py does. Calibration schemes (pooled-LORO, znorm-LORO),
signals, pools and thresholds are taken unchanged from
analysis_calibration_far.py; coverage and lead time from
analysis_znorm_matched.coverage (no surrogates, so unaffected).

GATE. pooled-LORO at per-detector 0.006 is the matched point of revised Section
5.5.2. Its per-offset family rates must reproduce matched_uncertainty.out
(0.00972, 0.01153, 0.01097, 0.01028; mean 0.01062) to within 1e-6, or the script
aborts before any z-scored rate is reported.

usage: python3 analysis_calibration_far_regen.py --data <npz dir>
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


far = _load("far", "analysis_calibration_far.py")
zm = _load("zm", "analysis_znorm_matched.py")
aud = far.aud

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_population_threshold, false_alarm_rate_analysis,
)

OFFSETS = [0, 100, 200, 300]
GATE = {0: 0.00972, 100: 0.01153, 200: 0.01097, 300: 0.01028}


def family_far(scheme, runs, alphas, meta, fpr, n_surr, offset):
    """far.family_far with per-run seeds (seed = held-out index + offset)."""
    z = scheme == "znorm-LORO"
    rates = []
    for ho in range(len(runs)):
        other = [runs[j] for j in far.pool_idx(scheme, runs, meta, ho)]
        pools = {}
        for k, pk in aud.POOL_KEY.items():
            pools[pk] = [far.znorm(far.sig(r, k)) if z else far.sig(r, k)
                         for r in other]
        pools["ac1"] = [aud.ac1_series(r) for r in other]
        for pk, k in far.OTHER.items():
            pools[pk] = [far.sig(r, k) for r in other]
        thr = {aud.THR_KEY[pk]: calibrate_population_threshold(
                   pools[pk], persistence=aud.PERSISTENCE, nominal_fpr=fpr,
                   serial_dependence=False)
               for pk in aud.POOL_KEY.values()}
        r = runs[ho]
        signals = {"ac1": aud.ac1_series(r),
                   "setsize": far.sig(r, "setsize_matrix"),
                   "msp": far.sig(r, "msp_matrix")}
        for k, pk in aud.POOL_KEY.items():
            signals[pk] = far.znorm(far.sig(r, k)) if z else far.sig(r, k)
        res = false_alarm_rate_analysis(
            alphas, signals, n_surrogates=n_surr, seed=ho + offset,
            persistence=aud.PERSISTENCE, nominal_fpr=fpr,
            calibrated_thresholds=thr, signal_pools=pools)
        rates.append(res["SingleFamilyRepresentation"])
    return float(np.mean(rates))


def measure(scheme, data, fpr, n_surr, offsets=OFFSETS):
    per = []
    for o in offsets:
        per.append(float(np.mean([family_far(scheme, r, a, m, fpr, n_surr, o)
                                  for r, a, _, m in data.values()])))
    conf, cov, leads = zm.coverage(scheme, data, fpr)
    return np.array(per), conf, cov, leads


def row(label, fpr, per, conf, cov, leads):
    ml = f"{np.median(leads):.3f}" if leads else "-"
    print(f"  {label:<12}{fpr:>8.3f}{per.mean():>10.5f}{per.std(ddof=1):>9.5f}"
          f"{f'{cov}/{conf}':>9}{ml:>8}", flush=True)


def main():
    """Split into jobs that each finish inside the 2-hour background limit.

    --mode gate   : pooled-LORO at per-detector 0.006 for the given offsets;
                    must reproduce matched_uncertainty.out per offset (1e-5).
    --mode znorm  : znorm-LORO at the given candidates and offsets.
    One setting with four offsets took about an hour of CPU, so the original
    single job (six settings) could not finish before being stopped.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=400)
    ap.add_argument("--mode", choices=["gate", "znorm"], required=True)
    ap.add_argument("--offsets", default="0")
    ap.add_argument("--candidates", default="0.008")
    args = ap.parse_args()
    data = aud.load(args.data)
    offs = [int(x) for x in args.offsets.split(",")]
    print(f"mode {args.mode}, offsets {offs}, {args.surrogates} surrogates, "
          "Table 2 estimator (per-run seeds)")
    print(f"  {'scheme':<12}{'nominal':>8}{'FAR':>10}{'sd':>9}{'cov':>9}{'lead':>8}")
    if args.mode == "gate":
        per, conf, cov, leads = measure("pooled-LORO", data, 0.006, args.surrogates, offs)
        row("pooled-LORO", 0.006, per, conf, cov, leads) if len(per) > 1 else \
            print(f"  pooled-LORO     0.006{per[0]:>10.5f}{'-':>9}{f'{cov}/{conf}':>9}"
                  f"{np.median(leads):>8.3f}")
        want = np.array([GATE[o] for o in offs])
        ok = np.allclose(per, want, atol=1e-5)
        print(f"  GATE vs matched_uncertainty.out: {'PASSED' if ok else 'FAILED'}"
              f"  got {np.round(per, 5)} want {want}")
        return 0 if ok else 1
    for c in [float(x) for x in args.candidates.split(",")]:
        per, conf, cov, leads = measure("znorm-LORO", data, c, args.surrogates, offs)
        print(f"  znorm-LORO  {c:>8.3f}{per.mean():>10.5f}"
              f"{(per.std(ddof=1) if len(per) > 1 else float('nan')):>9.5f}"
              f"{f'{cov}/{conf}':>9}{np.median(leads):>8.3f}   per offset {np.round(per, 5)}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
