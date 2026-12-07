"""Tau sensitivity across all four experiments.

Addresses R1#5, R1#6, R2#5, R4#5:
  * the published sensitivity analysis covered only FDA-radiography, while
    almost all failures occur under linear blending;
  * tau = 0.70 is applied to BOTH accuracy and AUROC, which are different
    scales (chance is the majority-class rate for one, 0.50 for the other).

The dual-family Shell side calls the study's own analyze_experiment_posthoc
with the threshold varied -- NOT a hand reconstruction. An earlier version of
this script rebuilt the Shell onset by hand and disagreed with the published
warned-set, because AC1 is LORO-calibrated with serial_dependence=True while
the other detectors are not. Using the authoritative function removes that
whole class of error.

The single-family side uses matched_specificity_audit.family_onset at the
matched operating point. 16 Nov 2026: the operating point is now an argument,
defaulting to per-detector 0.006, the matched point of revised Section 5.5.2
(family FAR 0.011 against the Shell's 0.010 on the Table 2 estimator). The
first run of this script used 0.01, the superseded matched point (FAR 0.019);
its output (tau_sens.out) must not be quoted alongside the revised 5.5.2.
GATE: at tau = 0.70 the script must reproduce 19 confirmed, Shell 3/19,
family 11/19 and median lead 0.211, or it aborts.

usage: python3 analysis_tau_sensitivity.py --data <npz dir>
"""
import os
import sys
import glob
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
    analyze_experiment_posthoc, detect_persistent_failure,
)

ARCHS = ["ResNet18", "DenseNet121", "ViT_B16"]
EXPERIMENTS = [
    ("FDA-radiography",       "raw_signals_",          False),
    ("FDA-histopathology",    "exp2_raw_signals_",     True),
    ("Linear-radiography",    "linshift_raw_signals_", False),
    ("Linear-histopathology", "exp2lin_raw_signals_",  True),
]
TAU_GRID = (0.60, 0.65, 0.70, 0.75, 0.80)


def load_by_arch(data_dir, prefix):
    raw = {a: [] for a in ARCHS}
    for f in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        b = os.path.basename(f)
        if not b.startswith(prefix):
            continue
        a = next((x for x in ARCHS if x in b), None)
        if a is None:
            continue
        with np.load(f, allow_pickle=True) as z:
            raw[a].append({k: z[k] for k in z.files})
    return raw


def shell_counts(raw, tau, is_auc, n_boot):
    """Confirmed failures and Shell-warned count, from the study's own code."""
    r = analyze_experiment_posthoc(raw, threshold=tau, n_boot=n_boot,
                                   metric_is_auc=is_auc)
    # status_counts semantics (verified against the published tau=0.70 result):
    #   observed         -- failure occurred AND the Shell fired before it
    #   unwarned_failure -- failure occurred, Shell did not fire in time
    #   lower_bound      -- RIGHT-CENSORED: no failure in range, so Delta-alpha
    #                       is only a lower bound. NOT a failure.
    #   non_estimable    -- neither a failure nor an estimable onset
    # So confirmed = observed + unwarned_failure, and Shell-warned = observed.
    # Counting lower_bound as a failure inflates the denominator at low tau,
    # where most runs never cross; an assertion against an independent count
    # of confirmed failures catches exactly that.
    conf = warned = 0
    for _, d in r["by_arch"].items():
        s = d["delta_alpha"]["status_counts"]
        warned += s["observed"]
        conf += s["observed"] + s["unwarned_failure"]
    return conf, warned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--fpr", type=float, default=0.006,
                    help="per-detector nominal rate of the matched point")
    args = ap.parse_args()

    # single-family onsets are tau-independent: compute once
    data = aud.load(args.data)
    single_onsets = {}
    print("computing single-family LORO onsets (tau-independent)...", flush=True)
    for name, (runs, alphas, _, _) in data.items():
        single_onsets[name] = aud.family_onset(runs, alphas, args.fpr)
        print(f"  {name}", flush=True)

    raws = {name: load_by_arch(args.data, pre) for name, pre, _ in EXPERIMENTS}
    is_auc = {name: ia for name, _, ia in EXPERIMENTS}

    def single_counts(name, tau):
        runs, alphas, uses_auroc, _ = data[name]
        on = single_onsets[name]
        conf = cov = 0
        leads = []
        for i, run in enumerate(runs):
            f = detect_persistent_failure(alphas, aud.perf_curve(run, uses_auroc),
                                          tau, aud.PERSISTENCE)
            if not f["sustained"]:
                continue
            conf += 1
            a_star = alphas[f["idx"]]
            if on[i] is not None and on[i] < a_star:
                cov += 1
                leads.append(a_star - on[i])
        return conf, cov, leads

    print("\n" + "=" * 94)
    print("TABLE A   tau applied jointly to accuracy and AUROC (published convention)")
    print("=" * 94)
    print(f"{'tau':>5}{'confirmed':>11}{'Shell cov':>12}{'single-family cov':>20}"
          f"{'median lead':>14}")
    rows_a = []
    for tau in TAU_GRID:
        C = W = SC = 0
        leads = []
        per = {}
        for name, _, _ in EXPERIMENTS:
            c1, w = shell_counts(raws[name], tau, is_auc[name], args.n_boot)
            c2, s, L = single_counts(name, tau)
            assert c1 == c2, f"{name} tau={tau}: confirmed mismatch {c1} vs {c2}"
            C += c1; W += w; SC += s; leads += L
            per[name] = c1
        ml = f"{np.median(leads):.3f}" if leads else "--"
        print(f"{tau:>5.2f}{C:>11}{f'{W}/{C} = {W/C:.3f}':>12}"
              f"{f'{SC}/{C} = {SC/C:.3f}':>20}{ml:>14}")
        print(f"      per-experiment confirmed: {per}", flush=True)
        if abs(tau - 0.70) < 1e-9:
            ok = (C, W, SC) == (19, 3, 11) and round(float(np.median(leads)), 3) == 0.211
            print(f"      GATE at tau=0.70: {'PASSED' if ok else 'FAILED'}", flush=True)
            if not ok:
                raise SystemExit("gate failed: does not reproduce 19 / 3 / 11 / 0.211")
        rows_a.append((tau, C, W, SC))

    print("\n" + "=" * 94)
    print("TABLE B   tau_accuracy and tau_AUROC varied independently")
    print("          (answers: one threshold applied to two different scales)")
    print("=" * 94)
    print(f"{'tau_acc':>8}{'tau_auc':>9}{'confirmed':>11}{'Shell cov':>12}"
          f"{'single-family cov':>20}{'median lead':>14}")
    for ta in (0.65, 0.70, 0.75):
        for tu in (0.65, 0.70, 0.75):
            C = W = SC = 0
            leads = []
            for name, _, ia in EXPERIMENTS:
                tau = tu if ia else ta
                c1, w = shell_counts(raws[name], tau, ia, args.n_boot)
                c2, s, L = single_counts(name, tau)
                C += c1; W += w; SC += s; leads += L
            ml = f"{np.median(leads):.3f}" if leads else "--"
            print(f"{ta:>8.2f}{tu:>9.2f}{C:>11}{f'{W}/{C} = {W/C:.3f}':>12}"
                  f"{f'{SC}/{C} = {SC/C:.3f}':>20}{ml:>14}", flush=True)


if __name__ == "__main__":
    main()
