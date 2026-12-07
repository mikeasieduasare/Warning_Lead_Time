"""Calibration-scheme sensitivity.

R1#13 : "Table 2 reveals large differences in false-alarm behaviour across
         experiments. Determine whether these are due to the nature of the
         datasets, the distributions of the scores, or the instability of the
         calibration procedure."
R1#14 : "Leave-one-run-out calibration exploits information across
         architectures with different feature and score distributions. Does
         architecture-specific calibration or score normalization improve
         threshold stability and warning coverage?"
R3#9  : "Clarify the calibration-procedure distinction and its implications
         for comparing detectors."
R4#7  : "The LORO procedure pools nominal-region data across architectures even
         though detector-score distributions may differ substantially between
         model families. The manuscript acknowledges this but provides no
         experimental assessment of architecture-specific calibration."

Three schemes, same detectors, same onset rule, same matched operating point:

  pooled-LORO   (published) leave one run out of all 9; the pool mixes
                architectures.
  arch-LORO     leave one seed out WITHIN its architecture; the pool is the
                other 2 seeds of the same architecture only.
  znorm-LORO    each run's signal standardised by its OWN nominal-region mean
                and sd before pooling, then leave-one-run-out across all 9.
                This is the "score normalization" half of R1#14: it removes
                between-architecture scale differences without shrinking the
                pool the way arch-LORO does.

Reported per detector: threshold dispersion across folds (the direct measure of
"threshold stability"), and per experiment: single-family coverage and median
lead at the matched operating point.

usage: python3 analysis_calibration_schemes.py --data <npz dir>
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
    calibrate_population_threshold, apply_onset_threshold,
    detect_persistent_failure,
)

FPR = 0.01            # matched operating point, alpha_rep(FAR=0.02)
BASELINE_FRAC = 0.4   # nominal region, matching calibrate_population_threshold


def sig(run, key):
    return np.asarray(run[key], float).mean(axis=1)


def znorm(v):
    """Standardise by the run's OWN nominal region (first 40% of levels)."""
    n = max(2, int(len(v) * BASELINE_FRAC))
    mu, sd = np.nanmean(v[:n]), np.nanstd(v[:n])
    return (v - mu) / sd if sd > 0 else v - mu


def pools_for(scheme, runs, meta, held_out):
    """Indices of the runs whose nominal data form the calibration pool."""
    if scheme == "arch-LORO":
        arch = meta[held_out][0]
        return [j for j in range(len(runs))
                if j != held_out and meta[j][0] == arch]
    return [j for j in range(len(runs)) if j != held_out]


def evaluate(scheme, runs, alphas, meta):
    """Returns (onsets per run, {detector: [thresholds across folds]})."""
    onsets = []
    thr_log = {pk: [] for pk in aud.POOL_KEY.values()}
    for ho in range(len(runs)):
        idx = pools_for(scheme, runs, meta, ho)
        first = None
        for k, pk in aud.POOL_KEY.items():
            pool = [sig(runs[j], k) for j in idx]
            v = sig(runs[ho], k)
            if scheme == "znorm-LORO":
                pool = [znorm(p) for p in pool]
                v = znorm(v)
            t = calibrate_population_threshold(
                pool, persistence=aud.PERSISTENCE, nominal_fpr=FPR,
                serial_dependence=False)
            thr_log[pk].append(float(t) if t is not None and np.isfinite(t) else np.nan)
            a = apply_onset_threshold(alphas, v, t, persistence=aud.PERSISTENCE,
                                      nominal_fpr=FPR)["alpha_ews"]
            if a is not None and (first is None or a < first):
                first = a
        onsets.append(first)
    return onsets, thr_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = aud.load(args.data)
    schemes = ["pooled-LORO", "arch-LORO", "znorm-LORO"]

    print("=" * 100)
    print("THRESHOLD STABILITY   dispersion of the calibrated threshold across folds")
    print("  CV = sd/|mean| across the 9 folds. Lower = more stable.")
    print("=" * 100)
    print(f"{'experiment':<24}{'detector':<14}" + "".join(f"{s:>20}" for s in schemes))

    cov_rows = []
    for name, (runs, alphas, uses_auroc, meta) in data.items():
        res = {s: evaluate(s, runs, alphas, meta) for s in schemes}
        for pk in aud.POOL_KEY.values():
            cells = []
            for s in schemes:
                t = np.asarray(res[s][1][pk], float)
                t = t[np.isfinite(t)]
                cv = (np.std(t) / abs(np.mean(t))) if len(t) and np.mean(t) != 0 else np.nan
                cells.append(f"{np.mean(t):.3g} (CV {cv:.3f})" if len(t) else "n/a")
            print(f"{name:<24}{pk:<14}" + "".join(f"{c:>20}" for c in cells))
        print()

        # coverage at the matched operating point
        row = {"name": name}
        for s in schemes:
            onsets = res[s][0]
            conf = cov = 0
            leads = []
            for i, run in enumerate(runs):
                f = detect_persistent_failure(alphas, aud.perf_curve(run, uses_auroc),
                                              aud.TAU, aud.PERSISTENCE)
                if not f["sustained"]:
                    continue
                conf += 1
                a_star = alphas[f["idx"]]
                if onsets[i] is not None and onsets[i] < a_star:
                    cov += 1
                    leads.append(a_star - onsets[i])
            row[s] = (conf, cov, leads)
        cov_rows.append(row)

    print("=" * 100)
    print("WARNING COVERAGE at the matched operating point, by calibration scheme")
    print("=" * 100)
    print(f"{'experiment':<24}{'confirmed':>11}" + "".join(f"{s:>22}" for s in schemes))
    tot = {s: [0, 0, []] for s in schemes}
    for row in cov_rows:
        cells = []
        conf = row[schemes[0]][0]
        for s in schemes:
            c, v, L = row[s]
            cells.append(f"{v}/{c}" + (f" lead {np.median(L):.3f}" if L else " lead --"))
            tot[s][0] += c; tot[s][1] += v; tot[s][2] += L
        print(f"{row['name']:<24}{conf:>11}" + "".join(f"{c:>22}" for c in cells))
    print()
    print(f"{'TOTAL':<24}{tot[schemes[0]][0]:>11}", end="")
    for s in schemes:
        c, v, L = tot[s]
        ml = f"{np.median(L):.3f}" if L else "--"
        print(f"{f'{v}/{c}={v/c:.3f} ld {ml}':>22}", end="")
    print("\n\nPublished (pooled-LORO) single-family result: 11/19 = 0.579, median lead 0.211.")


if __name__ == "__main__":
    main()
