"""Grid-resolution and window-length sensitivity.

R1#9  / R4#6 : "Experiment design is limited to 20 equidistant shift levels.
                How sensitive are the estimated Critical Failure Points and
                warning onsets to this resolution?"
R1#11       : "Variance and skewness are computed using five-point sliding
                windows. Is this enough? Check if bigger windows change
                red-flag behaviour."

Both reuse the study's own analyze_experiment_posthoc so the Shell is computed
by the authoritative path, not a reconstruction.

GRID: the 20-level grid is subsampled to 10 levels, taking even indices and
odd indices separately -- two independent coarse views of the same runs. Note
that persistence=2 on a 10-level grid demands two consecutive COARSE levels,
i.e. a span twice as wide in alpha, so the coarse rule is strictly harder to
satisfy. That is a property of the resolution question itself, not a flaw.

WINDOW: only the dynamical family uses sliding windows, so the window length
affects AC1 -- hence the Shell and the CSD audit -- and leaves the
representation family untouched. The window is forced by wrapping the module's
windowed_ews_indicators, because analyze_experiment_posthoc computes AC1
internally with the default.

usage: python3 analysis_grid_and_window.py --data <npz dir> [--mode grid|window|both]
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

import enhanced_ews_pipeline as eep  # noqa: E402
from enhanced_ews_pipeline import detect_persistent_failure  # noqa: E402

ARCHS = ["ResNet18", "DenseNet121", "ViT_B16"]
EXPERIMENTS = [
    ("FDA-radiography",       "raw_signals_",          False),
    ("FDA-histopathology",    "exp2_raw_signals_",     True),
    ("Linear-radiography",    "linshift_raw_signals_", False),
    ("Linear-histopathology", "exp2lin_raw_signals_",  True),
]
TAU = 0.70
MATRIX_KEYS = ("entropy_matrix", "correct_matrix", "mahalanobis_matrix",
               "energy_matrix", "mc_dropout_var_matrix", "msp_matrix",
               "setsize_matrix", "prob_matrix")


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


def subsample(raw, offset):
    """Keep every other alpha level, starting at `offset`."""
    out = {}
    for arch, runs in raw.items():
        new = []
        for r in runs:
            d = dict(r)
            d["alphas"] = np.asarray(r["alphas"])[offset::2]
            for k in MATRIX_KEYS:
                if k in r:
                    d[k] = np.asarray(r[k])[offset::2]
            for k in ("accuracy", "auc_curve", "ac1_detrended"):
                if k in r:
                    d[k] = np.asarray(r[k])[offset::2]
            new.append(d)
        out[arch] = new
    return out


def summarise(raw, is_auc, n_boot):
    """confirmed failures, Shell-warned, and the CSD audit fraction."""
    r = eep.analyze_experiment_posthoc(raw, threshold=TAU, n_boot=n_boot,
                                       metric_is_auc=is_auc)
    conf = warned = 0
    csd_num = csd_den = 0
    for _, d in r["by_arch"].items():
        s = d["delta_alpha"]["status_counts"]
        warned += s["observed"]
        conf += s["observed"] + s["unwarned_failure"]
        # csd_audit: {'fraction_rising_before_failure', 'n_evaluable',
        #             'n_total', 'per_run': [{'rises_before_failure',
        #             'evaluable', 'slope', ...}]}
        c = d.get("csd_audit") or {}
        for pr in c.get("per_run", []):
            if pr.get("evaluable"):
                csd_den += 1
                csd_num += bool(pr.get("rises_before_failure"))
    return conf, warned, csd_num, csd_den


def alpha_stars(raw, is_auc):
    out = []
    for arch in ARCHS:
        for r in raw[arch]:
            alphas = np.asarray(r["alphas"], float)
            curve = aud.perf_curve(r, is_auc)
            f = detect_persistent_failure(alphas, curve, TAU, aud.PERSISTENCE)
            out.append(float(alphas[f["idx"]]) if f["sustained"] else None)
    return out


def run_grid(data_dir, n_boot):
    print("=" * 92)
    print("GRID RESOLUTION   20 levels (published) vs two 10-level subsamples")
    print("=" * 92)
    print(f"{'experiment':<24}{'view':<14}{'confirmed':>11}{'Shell warned':>14}"
          f"{'median alpha*':>15}")
    tot = {}
    for name, pre, ia in EXPERIMENTS:
        raw = load_by_arch(data_dir, pre)
        for label, r in (("20 levels", raw), ("10 (even)", subsample(raw, 0)),
                         ("10 (odd)", subsample(raw, 1))):
            c, w, _, _ = summarise(r, ia, n_boot)
            a = [x for x in alpha_stars(r, ia) if x is not None]
            ms = f"{np.median(a):.3f}" if a else "--"
            print(f"{name:<24}{label:<14}{c:>11}{w:>14}{ms:>15}")
            tot.setdefault(label, [0, 0])
            tot[label][0] += c; tot[label][1] += w
        print()
    print("TOTALS across all four experiments:")
    for label, (c, w) in tot.items():
        print(f"  {label:<12} confirmed={c:<4} Shell warned={w}"
              f"  coverage={w/c:.3f}" if c else f"  {label}: none")
    print("\nNote: persistence=2 on a 10-level grid spans twice the alpha range,")
    print("so the coarse rule is strictly harder to satisfy than the fine one.")


def run_window(data_dir, n_boot):
    print("=" * 92)
    print("WINDOW LENGTH   sliding window for the dynamical (AC1) family")
    print("=" * 92)
    print("Only AC1 uses windows, so the representation family is unaffected;")
    print("this moves the Shell and the CSD audit only.\n")
    print(f"{'window':<9}{'confirmed':>11}{'Shell warned':>14}{'Shell coverage':>17}"
          f"{'CSD positive':>15}")
    orig = eep.windowed_ews_indicators
    try:
        for win in (5, 7, 9):
            def patched(state_series, window=win, detrend=True,
                        detrend_sigma=2.0, _o=orig, _w=win):
                return _o(state_series, window=_w, detrend=detrend,
                          detrend_sigma=detrend_sigma)
            eep.windowed_ews_indicators = patched
            C = W = CN = CD = 0
            for name, pre, ia in EXPERIMENTS:
                c, w, cn, cd = summarise(load_by_arch(data_dir, pre), ia, n_boot)
                C += c; W += w; CN += cn; CD += cd
            csd = f"{CN}/{CD}" if CD else "n/a"
            print(f"{win:<9}{C:>11}{W:>14}{f'{W}/{C} = {W/C:.3f}':>17}{csd:>15}")
    finally:
        eep.windowed_ews_indicators = orig
    print("\nPublished CSD result: 10 of 19 confirmed failures showed a positive")
    print("pre-failure AC1 trend (chance-level, p=1.00).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["grid", "window", "both"], default="both")
    ap.add_argument("--n-boot", type=int, default=60)
    args = ap.parse_args()
    if args.mode in ("grid", "both"):
        run_grid(args.data, args.n_boot); print()
    if args.mode in ("window", "both"):
        run_window(args.data, args.n_boot)


if __name__ == "__main__":
    main()
