"""Does the Shell still lose at MATCHED SYSTEM false-alarm rate? (R3#5 follow-on)

THE ISSUE. The audit matches at the PER-DETECTOR NOMINAL rate: the single family
is given the same 0.01 per-detector rate the Shell's components use, which yields
a family-level FAR of 0.02. But the Shell is an AND-fusion, so its ACHIEVED
system false-alarm rate is far lower -- measured at 0.0010 in
analysis_table2_loro_far.py, roughly 20x stricter than the 0.02 it is compared
against.

Under that reading the published comparison handicaps the Shell: it is held to a
much stricter operating point than its competitor, which suppresses its coverage.
Since the Shell's warned set is exactly AC1's (analysis_shell_ceiling.py), and a
looser threshold makes AC1 fire more, the Shell's coverage could rise under
system-level matching. The reframed paper's central claim -- single family beats
Shell -- has to survive that. This tests it.

METHOD. Sweep the per-detector nominal rate upward. At each candidate, with LORO
thresholds throughout:
  * measure the Shell's ACHIEVED system FAR (the SafetyShell key of the study's
    own false_alarm_rate_analysis, joint dependence-preserving surrogates);
  * compute Shell coverage of confirmed failures.
Then read off coverage at the candidate whose system FAR reaches 0.02, and
compare it against the single family's 11/19 at that same 0.02.

Shell onset = the LATER of the dynamical onset (AC1) and the representation
family onset, since corroboration is only achieved once both have fired.
AC1 is calibrated with serial_dependence=True and the representation detectors
with False, mirroring the pipeline's detector_specs.

VALIDATION GATE. At the published operating point (per-detector 0.01) this must
reproduce 3/19 AND the exact published warned set. If it does not, the
reconstruction is wrong and the sweep is meaningless -- the script aborts rather
than reporting numbers. (An earlier hand reconstruction of the Shell failed
precisely this check.)

usage: python3 analysis_shell_system_matched.py --data <npz dir>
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
    "t2", os.path.join(HERE, "analysis_table2_loro_far.py"))
t2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(t2)
aud = t2.aud

from enhanced_ews_pipeline import (  # noqa: E402
    calibrate_population_threshold, detect_persistent_failure,
)

TARGET = 0.02
FAMILY_AT_TARGET = (11, 19)   # published single-family result at FAR 0.02


def onset(alphas, sig, pool, fpr, sdep):
    t = calibrate_population_threshold(
        pool, persistence=aud.PERSISTENCE, nominal_fpr=fpr, serial_dependence=sdep)
    return aud.apply_onset_threshold(alphas, sig, t, persistence=aud.PERSISTENCE,
                                     nominal_fpr=fpr)["alpha_ews"]


def shell_coverage(data, fpr):
    """Shell coverage of confirmed failures at per-detector nominal rate `fpr`."""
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

            a_dyn = onset(alphas, t2.series(r, None),
                          [t2.series(runs[j], None) for j in idx], fpr, True)
            a_rep = None
            for k, _pk in aud.POOL_KEY.items():
                a = onset(alphas, t2.series(r, k),
                          [t2.series(runs[j], k) for j in idx], fpr, False)
                if a is not None and (a_rep is None or a < a_rep):
                    a_rep = a

            if a_dyn is None or a_rep is None:
                continue
            a_shell = max(a_dyn, a_rep)          # corroboration achieved
            if a_shell < a_star:
                warned.add((name, meta[ho][0], meta[ho][1]))
                leads.append(a_star - a_shell)
    return conf, warned, leads


def shell_far(data, fpr, n_surr):
    vals = []
    for _, (runs, alphas, _, _) in data.items():
        vals.append(t2.rates(runs, alphas, fpr, n_surr, loro=True)["SafetyShell"])
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogates", type=int, default=250)
    ap.add_argument("--candidates", default="0.01,0.02,0.05,0.10,0.15,0.20")
    args = ap.parse_args()
    data = aud.load(args.data)

    # ---- validation gate -------------------------------------------------
    conf, warned, leads = shell_coverage(data, 0.01)
    print("VALIDATION at the published operating point (per-detector 0.01)")
    print(f"  reconstructed Shell coverage : {len(warned)}/{conf}")
    print(f"  published                    : 3/19")
    ok = (len(warned) == 3 and conf == 19 and warned == set(aud.SHELL_WARNED))
    print(f"  warned set matches published : {warned == set(aud.SHELL_WARNED)}")
    if not ok:
        print("\n  MISMATCH -- reconstruction is wrong. Aborting; no numbers reported.")
        print(f"  reconstructed: {sorted(warned)}")
        print(f"  published:     {sorted(aud.SHELL_WARNED)}")
        return 1
    print("  PASSED\n")

    # ---- sweep -----------------------------------------------------------
    print(f"Shell at increasing operating points ({args.surrogates} surrogates, LORO)")
    print(f"  target: achieved system FAR = {TARGET}, where the single family gets "
          f"{FAMILY_AT_TARGET[0]}/{FAMILY_AT_TARGET[1]}\n")
    print(f"{'nominal':>9}{'Shell system FAR':>19}{'Shell coverage':>18}{'median lead':>13}")
    rows = []
    for c in [float(x) for x in args.candidates.split(",")]:
        far = shell_far(data, c, args.surrogates)
        n, w, ld = shell_coverage(data, c)
        ml = f"{np.median(ld):.3f}" if ld else "--"
        print(f"{c:>9.3f}{far:>19.4f}{f'{len(w)}/{n} = {len(w)/n:.3f}':>18}{ml:>13}",
              flush=True)
        rows.append((c, far, len(w), n, ld))

    best = min(rows, key=lambda r: abs(r[1] - TARGET))
    c, far, w, n, ld = best
    fw, fn = FAMILY_AT_TARGET
    print(f"\nMATCHED SYSTEM OPERATING POINT: nominal {c} gives Shell FAR={far:.4f} "
          f"(target {TARGET})")
    print(f"  Shell at matched system FAR : {w}/{n} = {w/n:.3f}"
          + (f"  median lead {np.median(ld):.3f}" if ld else ""))
    print(f"  single family at FAR {TARGET}   : {fw}/{fn} = {fw/fn:.3f}")
    print()
    if w >= fw:
        print("  *** The Shell CLOSES or REVERSES the gap at matched system FAR. ***")
        print("  The reframed claim does NOT survive this matching convention.")
        print("  Do not draft the audit sections on the current framing.")
    else:
        print("  The Shell still loses at matched system specificity.")
        print("  The conclusion survives BOTH matching conventions -- report both.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
