"""Confirm the paired contingency table at the re-matched operating point.

WHY THIS IS NOT OPTIONAL. The re-matched search (family_matched_010.out) shows
the representation family reaching 11/19 with median lead 0.211 at a per-detector
nominal rate of 0.006, achieving an overall rate of 0.0105 against the
regenerated Shell's 0.0099. Coverage COUNT and median lead are identical to the
published operating point, but the published McNemar result (8 discordant pairs,
p = 0.0078) rests on the Shell's 3 warned failures being a SUBSET of the
family's 11. A count of 11 does not establish containment: a different 11 could
in principle miss one of the Shell's 3, which would give b = 7, c = 1 and a
different p.

This prints the two warned sets, the containment verdict, the 2x2 table and the
exact McNemar p, so Section 5.5.2's paired statistics can be restated at the new
operating point from a measurement rather than an assumption.

Both sets are computed under the same LORO procedure used everywhere else:
AC1 with serial_dependence=True, representation detectors with False.

usage: python3 analysis_matched_pairing.py --data <npz dir> [--nominal 0.006]
"""
import os
import sys
import argparse
import importlib.util
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_s = importlib.util.spec_from_file_location(
    "fc", os.path.join(HERE, "analysis_family_curve.py"))
fc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(fc)
sm, aud = fc.sm, fc.sm.aud


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) * 0.5 ** n
    return min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--nominal", type=float, default=0.006)
    args = ap.parse_args()
    data = aud.load(args.data)

    # Shell at the published 5 per cent per-detector rate, with its own gate.
    s_conf, s_warned, s_leads = sm.shell_coverage(data, 0.01)
    gate = (len(s_warned) == 3 and s_conf == 19
            and s_warned == set(aud.SHELL_WARNED))
    print("VALIDATION of the Shell warned set")
    print(f"  reconstructed : {len(s_warned)}/{s_conf}")
    print(f"  matches published set : {s_warned == set(aud.SHELL_WARNED)}")
    if not gate:
        print(f"\n  MISMATCH -- aborting.\n  got: {sorted(s_warned)}")
        return 1
    print("  PASSED\n")

    f_conf, f_warned, f_leads = fc.family_coverage(data, args.nominal)
    assert f_conf == s_conf, (f_conf, s_conf)

    print(f"Representation family at per-detector nominal {args.nominal}")
    print(f"  coverage : {len(f_warned)}/{f_conf}")
    print("  warned   :")
    for x in sorted(f_warned):
        mark = "  <- also warned by Shell" if x in s_warned else ""
        print(f"    {x}{mark}")
    print("\n  Shell warned :")
    for x in sorted(s_warned):
        mark = "" if x in f_warned else "  <- NOT in family set"
        print(f"    {x}{mark}")

    contained = s_warned <= f_warned
    print(f"\n  Shell set is a subset of family set : {contained}")
    if not contained:
        print(f"    missing: {sorted(s_warned - f_warned)}")

    both = len(s_warned & f_warned)
    b = len(f_warned - s_warned)        # family only
    c = len(s_warned - f_warned)        # Shell only
    neither = f_conf - both - b - c
    p = mcnemar_exact(b, c)

    print("\n  Paired 2x2 over the 19 confirmed failures")
    print(f"    both warned        : {both}")
    print(f"    family only        : {b}")
    print(f"    Shell only         : {c}")
    print(f"    neither            : {neither}")
    print(f"    discordant pairs   : {b + c}")
    print(f"    exact McNemar p    : {p:.4f}")

    import numpy as np
    print(f"\n  median lead, family : {np.median(f_leads):.3f}")
    print(f"  median lead, Shell  : {np.median(s_leads):.3f}")
    print(f"  coverage, family    : {len(f_warned) / f_conf:.3f}")
    print(f"  coverage, Shell     : {len(s_warned) / s_conf:.3f}")

    print("\nPublished values for comparison: 8 discordant pairs, p = 0.0078,")
    print("coverage 0.579 against 0.158, median lead 0.211 against 0.088.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
