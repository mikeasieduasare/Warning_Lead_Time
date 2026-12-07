"""Model confidence as a function of reliability (Conclusion claim, re-tested 16 Nov 2026).

Confidence = maximum softmax probability per image (msp_matrix), averaged over the
panel. Reliability = the study's performance measure (accuracy for radiography,
AUROC for histopathology; aud.perf_curve). Accuracy (correct_matrix) is also used
for the calibration gap, mean confidence minus accuracy, in every experiment.

Per run:
  rho      Spearman correlation between panel confidence and performance across the
           20 shift levels (positive = confidence falls with reliability, as it should)
  dconf    confidence at the Critical Failure Point minus confidence at alpha = 0
  dperf    performance at the Critical Failure Point minus performance at alpha = 0
  gap0/gap* calibration gap at alpha = 0 and at the Critical Failure Point
  wrongconf mean confidence of misclassified images at the Critical Failure Point

Robustness: the 19 confirmed failures on the full panels; all 36 runs (alpha = 0 vs
the last shift level); and the linear-blending runs re-evaluated on label-valid
(concordant) panels, where an accuracy drop cannot be a correct response to
changed content.

GATE: 19 confirmed failures at tau = 0.70.

usage: python3 -I analysis_confidence_reliability.py --data <npz dir> --conc <dir with conc_*.npy>
"""
import os, sys, argparse, importlib.util
import numpy as np
from scipy.stats import spearmanr, binomtest, wilcoxon, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
_s = importlib.util.spec_from_file_location("aud", os.path.join(HERE, "matched_specificity_audit.py"))
aud = importlib.util.module_from_spec(_s); _s.loader.exec_module(aud)
from enhanced_ews_pipeline import detect_persistent_failure


def auc(y, s):
    r = rankdata(s); pos = y == 1; n1 = pos.sum(); n0 = len(y) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_run(run, ua, alphas, idx=None):
    msp = np.asarray(run["msp_matrix"], float); cor = np.asarray(run["correct_matrix"], float)
    if idx is not None:
        msp, cor = msp[:, idx], cor[:, idx]
    conf = msp.mean(1); acc = cor.mean(1)
    if ua:
        pm = np.asarray(run["prob_matrix"], float); y = np.asarray(run["panel_labels"]).ravel()
        if idx is not None:
            pm, y = pm[:, idx], y[idx]
        perf = np.array([auc(y, pm[i]) for i in range(len(alphas))])
    else:
        perf = acc
    f = detect_persistent_failure(alphas, perf, aud.TAU, aud.PERSISTENCE)
    k = f["idx"] if f["sustained"] else None
    rho = spearmanr(conf, perf).correlation
    out = dict(conf=conf, perf=perf, acc=acc, rho=rho, fail=k is not None,
               gap0=conf[0] - acc[0], gapend=conf[-1] - acc[-1],
               dconf_end=conf[-1] - conf[0], dperf_end=perf[-1] - perf[0])
    if k is not None:
        wrong = cor[k] == 0
        out.update(k=k, dconf=conf[k] - conf[0], dperf=perf[k] - perf[0],
                   gapk=conf[k] - acc[k], wrongconf=msp[k][wrong].mean() if wrong.any() else np.nan,
                   wrong90=(msp[k][wrong] > 0.9).mean() if wrong.any() else np.nan)
    return out


def summarize(label, rows):
    F = [r for r in rows if r["fail"]]
    print(f"\n== {label}: {len(rows)} runs, {len(F)} confirmed failures")
    if F:
        dc = np.array([r["dconf"] for r in F]); dp = np.array([r["dperf"] for r in F])
        g0 = np.array([r["gap0"] for r in F]); gk = np.array([r["gapk"] for r in F])
        rose = int((dc > 0).sum())
        ratio = np.abs(dc) / np.abs(dp)
        print(f"  at failure: confidence rose from baseline in {rose}/{len(F)}; "
              f"confidence change median {np.median(dc):+.3f} (range {dc.min():+.3f} to {dc.max():+.3f})")
        print(f"  performance change median {np.median(dp):+.3f} (range {dp.min():+.3f} to {dp.max():+.3f})")
        print(f"  |confidence change| / |performance change|: median {np.median(ratio):.3f}, max {ratio.max():.3f}")
        print(f"  calibration gap (conf - acc): baseline median {np.median(g0):.3f}; at failure median {np.median(gk):.3f}; "
              f"widened in {int((gk > g0).sum())}/{len(F)}  (sign test p={binomtest(int((gk > g0).sum()), len(F)).pvalue:.2g})")
        wc = np.array([r["wrongconf"] for r in F]); w9 = np.array([r["wrong90"] for r in F])
        print(f"  misclassified images at failure: mean confidence median {np.nanmedian(wc):.3f} "
              f"(range {np.nanmin(wc):.3f}-{np.nanmax(wc):.3f}); share above 0.9 median {np.nanmedian(w9):.3f}")
        rf = np.array([r["rho"] for r in F])
        print(f"  Spearman(conf, perf) over shift levels: median {np.median(rf):+.3f}; negative in {int((rf < 0).sum())}/{len(F)}")
    rho = np.array([r["rho"] for r in rows])
    de = np.array([r["dconf_end"] for r in rows]); ge = np.array([r["gapend"] for r in rows]); g0 = np.array([r["gap0"] for r in rows])
    print(f"  all runs: Spearman(conf, perf) median {np.nanmedian(rho):+.3f}, negative in {int((rho < 0).sum())}/{len(rows)}; "
          f"confidence higher at the last level than at alpha=0 in {int((de > 0).sum())}/{len(rows)}; "
          f"gap wider at last level in {int((ge > g0).sum())}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--conc", required=True)
    a = ap.parse_args()
    data = aud.load(a.data)
    full, byexp = [], {}
    for name, (runs, alphas, ua, meta) in data.items():
        rs = [per_run(r, ua, alphas) for r in runs]
        for r, m in zip(rs, meta):
            r["name"], r["meta"] = name, m
        full += rs; byexp[name] = rs
    nf = sum(r["fail"] for r in full)
    print(f"GATE confirmed failures {nf}/36 runs (expect 19): {'PASS' if nf == 19 else 'FAIL'}")
    if nf != 19:
        return 1
    summarize("FULL PANELS, all experiments", full)
    for name, rs in byexp.items():
        summarize(name, rs)
    print("\nPer failure: experiment, run, alpha*, dconf, dperf, gap0 -> gap*, wrong-image confidence")
    for r in full:
        if r["fail"]:
            print(f"  {r['name']:22} {r['meta'][0]:12} s{r['meta'][1]}  a*={data[r['name']][1][r['k']]:.3f}  "
                  f"dconf {r['dconf']:+.3f}  dperf {r['dperf']:+.3f}  gap {r['gap0']:+.3f}->{r['gapk']:+.3f}  "
                  f"wrongconf {r['wrongconf']:.3f}")

    masks = {"Linear-radiography": np.flatnonzero(np.load(os.path.join(a.conc, "conc_rad_strict.npy"))),
             "Linear-histopathology": np.flatnonzero(np.load(os.path.join(a.conc, "conc_histo.npy")))}
    lv = []
    for name, idx in masks.items():
        runs, alphas, ua, meta = data[name]
        rs = [per_run(r, ua, alphas, idx) for r in runs]
        print(f"\n[label-valid panel {name}: n={len(idx)}]")
        summarize(f"LABEL-VALID {name}", rs)
        lv += rs
    summarize("LABEL-VALID, both linear experiments", lv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
