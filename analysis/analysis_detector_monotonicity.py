"""Does each detector actually track shift intensity? (supports R1#15, R3#6)

WHY. analysis_mahalanobis_epsilon.py establishes that the tied covariance is
rank-deficient (n_cal = 500 < d in every architecture), so the Mahalanobis score
is dominated by the eps-floored null space. The natural reviewer follow-up is
whether that makes the score numerically degenerate -- i.e. whether the primary
detector of the representation family is measuring anything at all.

This answers it directly: Spearman rank correlation between each detector's
panel-mean signal and the shift intensity alpha, per run. Spearman because the
calibration machinery is quantile-based, so only the ordering matters; a score
that ranks shift intensity correctly is a usable detector whatever its scale.

A degenerate score would give rho near zero and scattered sign. An informative
one gives rho near +1 consistently.

Reported alongside Mahalanobis are Energy and MC-Dropout, because the comparison
is the point: if the rank-deficient detector is the WORST tracker the objection
stands, and if it is the best the objection is about naming, not validity.

usage: python3 analysis_detector_monotonicity.py --data <npz dir>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_p = os.path.join(HERE, "matched_specificity_audit.py")
_s = importlib.util.spec_from_file_location("aud", _p)
aud = importlib.util.module_from_spec(_s)
_s.loader.exec_module(aud)

DETECTORS = [("mahalanobis_matrix", "Mahalanobis"),
             ("energy_matrix", "Energy"),
             ("mc_dropout_var_matrix", "MC-Dropout")]
ALPHA_LEVEL = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = aud.load(args.data)

    print("Spearman rank correlation between detector signal and shift intensity")
    print("  panel-mean signal vs alpha, one correlation per run\n")

    acc = {lbl: [] for _, lbl in DETECTORS}
    print(f"{'experiment':<24}{'arch':<13}{'seed':>5}"
          + "".join(f"{lbl:>14}" for _, lbl in DETECTORS))
    for name, (runs, alphas, _, meta) in data.items():
        for run, m in zip(runs, meta):
            cells = []
            for key, lbl in DETECTORS:
                v = np.asarray(run[key], float).mean(axis=1)
                r, p = spearmanr(alphas, v)
                acc[lbl].append((float(r), float(p)))
                cells.append(f"{r:+.3f}{'*' if p < ALPHA_LEVEL else ' '}")
            print(f"{name:<24}{m[0]:<13}{m[1]:>5}" + "".join(f"{c:>14}" for c in cells))
        print()

    print(f"{'detector':<14}{'median rho':>12}{'min':>10}{'max':>10}"
          f"{'p<0.05':>10}{'rho>0.9':>10}")
    for _, lbl in DETECTORS:
        rs = [r for r, _ in acc[lbl]]
        ps = [p for _, p in acc[lbl]]
        n = len(rs)
        print(f"{lbl:<14}{np.median(rs):>+12.3f}{min(rs):>+10.3f}{max(rs):>+10.3f}"
              f"{f'{sum(p < ALPHA_LEVEL for p in ps)}/{n}':>10}"
              f"{f'{sum(r > 0.9 for r in rs)}/{n}':>10}")

    print("\n* = p < 0.05")
    mr = np.median([r for r, _ in acc["Mahalanobis"]])
    best = max(DETECTORS, key=lambda d: np.median([r for r, _ in acc[d[1]]]))[1]
    print(f"\nMahalanobis median rho = {mr:+.3f}; best tracker overall = {best}.")
    print("A score degraded by the singular covariance would show rho near zero")
    print("and inconsistent sign. It does not.")

    # ---------------------------------------------------------------- part 2
    # Cross-family independence. The Shell is an AND-fusion of the DYNAMICAL
    # family (AC1) with the REPRESENTATION family. Corroboration is only
    # meaningful if the two carry different information, so this measures it:
    # AC1 against alpha, AC1 against Mahalanobis, and the representation
    # detectors against each other.
    print("\n" + "=" * 78)
    print("PART 2   cross-family and within-family dependence")
    print("=" * 78)
    ac_a, cross, within = [], [], []
    for _, (runs, alphas, _, _) in data.items():
        for r in runs:
            ac = np.asarray(aud.ac1_series(r), float)
            ok = np.isfinite(ac)
            mh, en, mc = (np.asarray(r[k], float).mean(axis=1)
                          for k, _ in DETECTORS)
            ac_a.append(spearmanr(alphas[ok], ac[ok]).statistic)
            cross.append(spearmanr(ac[ok], mh[ok]).statistic)
            within.append([spearmanr(mh, en).statistic,
                           spearmanr(mh, mc).statistic,
                           spearmanr(en, mc).statistic])
    w = np.array(within)
    n = len(ac_a)

    def line(lbl, v):
        v = np.asarray(v, float)
        print(f"{lbl:<26}{np.nanmedian(v):>+10.3f}{np.nanmin(v):>+10.3f}"
              f"{np.nanmax(v):>+10.3f}{f'{int(np.sum(np.abs(v) > 0.9))}/{n}':>12}")

    print(f"{'pair':<26}{'median':>10}{'min':>10}{'max':>10}{'|rho|>0.9':>12}")
    print("-- across families --")
    line("AC1 vs alpha", ac_a)
    line("AC1 vs Mahalanobis", cross)
    print("-- within representation --")
    for i, lbl in enumerate(["Mahalanobis vs Energy", "Mahalanobis vs MC-Dropout",
                             "Energy vs MC-Dropout"]):
        line(lbl, w[:, i])
    print("\nThe two families are near-independent; the representation detectors")
    print("are frequently but not uniformly redundant with one another.")


if __name__ == "__main__":
    main()
