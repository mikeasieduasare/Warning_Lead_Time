"""The single representation family's own operating curve (R3#5 / R4#2 follow-on).

WHY. analysis_shell_system_matched.py measured the Shell's coverage across ten
operating points spanning system false-alarm rates 0.0014 to 0.7516. The single
family has so far been measured at ONE point (FAR 0.0198, 11/19). So the current
comparison is a curve against a point, and the record forbids claiming ROC
dominance on that basis.

This measures the family's own curve over the same span, so the comparison
becomes curve against curve. Two outcomes matter:

  * the family's curve lies above the Shell's throughout -> genuine dominance,
    and the strongest form of the result;
  * the curves CROSS at low false-alarm rates -> the Shell wins in some regime,
    which must be reported rather than buried.

The second is a real possibility: at very strict thresholds the AND rule's low
false-alarm rate could in principle buy it an advantage, and the honest reason to
run this is to find out.

Family onset = earliest across the three representation detectors, LORO
calibrated, serial_dependence=False -- matching matched_specificity_audit.
Family FAR = the SingleFamilyRepresentation key of the study's own
false_alarm_rate_analysis, the same quantity the audit matches on.

VALIDATION GATE. At per-detector nominal 0.01 this must reproduce 11/19 with
median lead 0.211, the published single-family result. Aborts if it does not.

usage: python3 analysis_family_curve.py --data <npz dir>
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
    "sm", os.path.join(HERE, "analysis_shell_system_matched.py"))
sm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sm)
aud, t2 = sm.aud, sm.t2

from enhanced_ews_pipeline import detect_persistent_failure  # noqa: E402


def family_coverage(data, fpr):
    conf = 0
    warned = set()
    leads = []
    for name, (runs, alphas, uses_auroc, meta) in data.items():
        for ho, r in enumerate(runs):
            f = detect_persistent_failure(alphas, aud.perf_curve(r, uses_auroc),
                                          aud.TAU, aud.PERSISTENCE)
            if not f["sustained"]:
                continue
            conf += 1
            a_star = alphas[f["idx"]]
            idx = [j for j in range(len(runs)) if j != ho]
            a_rep = None
            for k in aud.POOL_KEY:
                a = sm.onset(alphas, t2.series(r, k),
                             [t2.series(runs[j], k) for j in idx], fpr, False)
                if a is not None and (a_rep is None or a < a_rep):
                    a_rep = a
            if a_rep is not None and a_rep < a_star:
                warned.add((name, meta[ho][0], meta[ho][1]))
                leads.append(a_star - a_rep)
    return conf, warned, leads


def family_far(data, fpr, n_surr):
    return float(np.mean([
        t2.rates(runs, alphas, fpr, n_surr, loro=True)["SingleFamilyRepresentation"]
        for _, (runs, alphas, _, _) in data.items()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=250)
    ap.add_argument("--candidates",
                    default="0.001,0.002,0.005,0.01,0.05,0.10,0.20,0.40")
    args = ap.parse_args()
    data = aud.load(args.data)

    conf, w, ld = family_coverage(data, 0.01)
    med = np.median(ld) if ld else float("nan")
    print("VALIDATION at the published operating point (per-detector 0.01)")
    print(f"  reconstructed : {len(w)}/{conf}  median lead {med:.3f}")
    print(f"  published     : 11/19  median lead 0.211")
    # The published 0.211 is a 3-decimal printed figure; the computed value is
    # 0.2105...  Compare at the published precision, not to machine epsilon.
    if not (len(w) == 11 and conf == 19 and abs(round(med, 3) - 0.211) < 1e-9):
        print("\n  MISMATCH -- aborting, no numbers reported.")
        return 1
    print("  PASSED\n")

    print(f"Single representation family operating curve ({args.surrogates} surrogates, LORO)")
    print(f"{'nominal':>9}{'family FAR':>13}{'coverage':>18}{'median lead':>13}")
    for c in [float(x) for x in args.candidates.split(",")]:
        far = family_far(data, c, args.surrogates)
        n, ww, ll = family_coverage(data, c)
        ml = f"{np.median(ll):.3f}" if ll else "--"
        print(f"{c:>9.3f}{far:>13.4f}{f'{len(ww)}/{n} = {len(ww)/n:.3f}':>18}{ml:>13}",
              flush=True)
    print("\nCompare against the Shell curve in shell_system_matched.out /")
    print("shell_extended.out at the SAME achieved false-alarm rate, not the same")
    print("nominal rate -- the two rules convert nominal to achieved differently.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
