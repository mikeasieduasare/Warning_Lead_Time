"""Matched-specificity audit restricted to label-valid failures.

Reruns the Section 5.5.2 audit over only those confirmed failures that
survive the label-validity test, i.e. runs whose performance still crosses
tau when the panel is restricted to source/target pairs carrying the SAME
label (where blending cannot invalidate the retained label).

Methodology is imported from matched_specificity_audit.py unchanged, so the
only thing that differs is which failures enter the denominator.

Two variants are reported:

  A  full-panel alpha*     -- the published failure definition, applied to
                              the cleaner failure set. Primary analysis.
  B  concordant alpha*      -- failure point re-measured on the concordant
                              subset too. Consistency check.

Detector onsets stay full-panel in both. Recalibrating the detectors on
concordant subsets would change the calibration population as well as the
failure set, confounding two things at once.

usage: python3 analysis_audit_label_valid.py --data <npz dir> [--fpr 0.01]
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "panel")  # panel label files

_p = os.path.join(HERE, "matched_specificity_audit.py")
_spec = importlib.util.spec_from_file_location("aud", _p)
aud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aud)

from enhanced_ews_pipeline import detect_persistent_failure, _auc_from_scores  # noqa

CONC = {
    "FDA-radiography":       np.flatnonzero(np.load(os.path.join(S, "conc_rad_strict.npy"))),
    "Linear-radiography":    np.flatnonzero(np.load(os.path.join(S, "conc_rad_strict.npy"))),
    "FDA-histopathology":    np.flatnonzero(np.load(os.path.join(S, "conc_histo.npy"))),
    "Linear-histopathology": np.flatnonzero(np.load(os.path.join(S, "conc_histo.npy"))),
}


def conc_curve(run, uses_auroc, ix):
    if uses_auroc:
        y = np.asarray(run["panel_labels"]).ravel()[ix]
        pm = np.asarray(run["prob_matrix"], float)[:, ix]
        return np.asarray([_auc_from_scores(y, pm[i, :]) for i in range(pm.shape[0])])
    return np.asarray(run["correct_matrix"], float)[:, ix].mean(axis=1)


def audit(data, fpr, use_conc_alpha, label_valid):
    both = dual_only = single_only = neither = 0
    leads, total = [], 0
    per_exp = {}
    for name, (runs, alphas, uses_auroc, meta) in data.items():
        onsets = aud.family_onset(runs, alphas, fpr)
        n_conf = n_cov = 0
        for i, run in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            if label_valid is not None and key not in label_valid:
                continue
            curve = (conc_curve(run, uses_auroc, CONC[name]) if use_conc_alpha
                     else aud.perf_curve(run, uses_auroc))
            fail = detect_persistent_failure(alphas, curve, aud.TAU, aud.PERSISTENCE)
            if not fail["sustained"]:
                continue
            n_conf += 1; total += 1
            a_star, o = alphas[fail["idx"]], onsets[i]
            single = o is not None and o < a_star
            dual = key in aud.SHELL_WARNED
            if single:
                n_cov += 1; leads.append(a_star - o)
            both += single and dual
            dual_only += dual and not single
            single_only += single and not dual
            neither += (not single) and (not dual)
        per_exp[name] = (n_conf, n_cov)
    return dict(total=total, cov=both + single_only, leads=np.asarray(leads),
                both=both, dual_only=dual_only, single_only=single_only,
                neither=neither, per_exp=per_exp)


def report(tag, r):
    print(f"\n{'='*70}\n{tag}\n{'='*70}")
    for k, (c, v) in r["per_exp"].items():
        print(f"  {k:24s} confirmed={c}  covered={v}")
    if r["total"] == 0:
        print("  no failures in set"); return
    L = r["leads"]
    print(f"\n  coverage {r['cov']}/{r['total']} = {r['cov']/r['total']:.3f}")
    if len(L):
        print(f"  median lead {np.median(L):.3f}  mean {L.mean():.3f}  n={len(L)}")
    print(f"  paired table: both={r['both']} dual-only={r['dual_only']} "
          f"single-only={r['single_only']} neither={r['neither']}")
    if r["dual_only"] == 0 and r["both"] + r["single_only"] > 0:
        print("  dual-family detections remain a strict subset of single-family")
    from scipy.stats import binomtest
    n = r["dual_only"] + r["single_only"]
    if n:
        p = binomtest(min(r["dual_only"], r["single_only"]), n, 0.5).pvalue
        print(f"  exact McNemar p={p:.4f}  (discordant pairs n={n})"
              f"{'  -- NO LONGER SIGNIFICANT at 0.05' if p >= 0.05 else ''}")
    else:
        print("  exact McNemar: no discordant pairs, test undefined")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fpr", type=float, default=0.01)
    args = ap.parse_args()
    data = aud.load(args.data)

    # Derive the label-valid set from the concordant curves rather than
    # hardcoding it, so it stays tied to the masks on disk.
    label_valid = set()
    for name, (runs, alphas, uses_auroc, meta) in data.items():
        for i, run in enumerate(runs):
            full = detect_persistent_failure(alphas, aud.perf_curve(run, uses_auroc),
                                             aud.TAU, aud.PERSISTENCE)
            if not full["sustained"]:
                continue
            c = detect_persistent_failure(alphas, conc_curve(run, uses_auroc, CONC[name]),
                                          aud.TAU, aud.PERSISTENCE)
            if c["sustained"]:
                label_valid.add((name, meta[i][0], meta[i][1]))
    print(f"label-valid failures: {len(label_valid)}")
    for k in sorted(label_valid):
        print(f"   {k[0]:24s} {k[1]:12s} seed{k[2]}")

    report("BASELINE  all confirmed failures, full-panel alpha* (published)",
           audit(data, args.fpr, False, None))
    report("VARIANT A  label-valid failures only, full-panel alpha*",
           audit(data, args.fpr, False, label_valid))
    report("VARIANT B  label-valid failures only, concordant-subset alpha*",
           audit(data, args.fpr, True, label_valid))


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    main()
