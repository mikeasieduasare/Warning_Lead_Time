"""Is the Shell capped by the dynamical family? (R1#18, R2#6, R3#1, R4#2)

WHY. The revision concedes that the Safety Shell warns in 3 of 19 confirmed
failures where the representation family alone warns in 11. The obvious reviewer
follow-up -- and the obvious internal worry -- is whether that gap is an artifact
of a weak representation detector. If a better detector were used, would the gap
close?

It cannot, and this shows why. The Shell is an AND-fusion: it fires only when
BOTH the dynamical family (AC1) and the representation family corroborate. So

    Shell coverage <= dynamical-family coverage

regardless of how good the representation side becomes. This measures the
dynamical family's coverage directly -- the ceiling -- and checks whether the
Shell is already sitting on it.

AC1 is LORO-calibrated with serial_dependence=True, matching the study's own
pipeline (an autocorrelation statistic is serially dependent by construction, so
the correction is methodologically required rather than chosen). The flag is
material, so the run is repeated with it off and both numbers are reported.

usage: python3 analysis_shell_ceiling.py --data <npz dir>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_p = os.path.join(HERE, "matched_specificity_audit.py")
_s = importlib.util.spec_from_file_location("aud", _p)
aud = importlib.util.module_from_spec(_s)
_s.loader.exec_module(aud)

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_population_threshold, detect_persistent_failure,
)

FPR = 0.01


def dynamical_coverage(data, serial_dependence):
    conf = 0
    warned = set()
    for name, (runs, alphas, uses_auroc, meta) in data.items():
        series = [np.asarray(aud.ac1_series(r), float) for r in runs]
        for ho, r in enumerate(runs):
            f = detect_persistent_failure(alphas, aud.perf_curve(r, uses_auroc),
                                          aud.TAU, aud.PERSISTENCE)
            if not f["sustained"]:
                continue
            conf += 1
            a_star = alphas[f["idx"]]
            pool = [series[j] for j in range(len(runs)) if j != ho]
            t = calibrate_population_threshold(
                pool, persistence=aud.PERSISTENCE, nominal_fpr=FPR,
                serial_dependence=serial_dependence)
            a = aud.apply_onset_threshold(alphas, series[ho], t,
                                          persistence=aud.PERSISTENCE,
                                          nominal_fpr=FPR)["alpha_ews"]
            if a is not None and a < a_star:
                warned.add((name, meta[ho][0], meta[ho][1]))
    return conf, warned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = aud.load(args.data)

    conf, w_true = dynamical_coverage(data, True)
    _, w_false = dynamical_coverage(data, False)

    print("DYNAMICAL FAMILY (AC1) coverage of confirmed failures")
    print(f"  serial_dependence=True  (as published) : {len(w_true)}/{conf}")
    print(f"  serial_dependence=False                : {len(w_false)}/{conf}")
    print()
    print("  warned set, serial_dependence=True:")
    for x in sorted(w_true):
        print(f"    {x}")
    print()
    print("  published Shell warned set:")
    for x in sorted(aud.SHELL_WARNED):
        print(f"    {x}")

    same = w_true == set(aud.SHELL_WARNED)
    print()
    print(f"  identical to the Shell's warned set: {same}")
    print()
    print("=" * 74)
    if same:
        print("  The Shell's warned set IS the dynamical family's warned set.")
        print("  The dynamical family is the binding constraint in every case, so")
        print(f"  Shell coverage is capped at {len(w_true)}/{conf} no matter how good the")
        print("  representation detector becomes. Improving the representation side")
        print("  raises single-family coverage only, and WIDENS the reported gap.")
        print("  The published 3 vs 11 is therefore a LOWER BOUND on that gap.")
    else:
        print("  Sets differ -- the ceiling argument does not hold as stated.")
        print(f"  Shell-only: {sorted(set(aud.SHELL_WARNED) - w_true)}")
        print(f"  Dyn-only:   {sorted(w_true - set(aud.SHELL_WARNED))}")
    print("=" * 74)
    print()
    print("  NOTE the serial_dependence flag: with it off, AC1 warns in")
    print(f"  {len(w_false)}/{conf}. The entire dynamical contribution rests on that")
    print("  correction. It is the right choice for an autocorrelation statistic,")
    print("  but it must be stated explicitly in Methods, not left implicit.")


if __name__ == "__main__":
    main()
