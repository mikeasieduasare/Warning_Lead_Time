"""Why does standardized calibration alarm on unshifted streams far more often than its
calibration-pool rate (0.21 against 0.014)? Review request, 19 Nov 2026.

Standardized calibration (Section 5.8.1, per-detector 0.008) replaces each run's
scores by z_k = (x_k - m) / s, with m, s the mean and SD (ddof 0) of that run's own
first 8 levels. The threshold is calibrated on surrogates resampled from the other
runs' standardized nominal values, which are those same 8 baseline levels, i.e.
IN-SAMPLE z values: each run's 8 values have mean exactly 0 and SD exactly 1, and
are bounded by sqrt(7) = 2.65. The alarm, however, is applied to levels 9 onward,
whose z values are OUT-OF-SAMPLE. Hypothesis: the threshold, set where in-sample
z values rarely exceed it, is exceeded far more often by out-of-sample values.

Tests
  A. The calibrated thresholds, and where they sit in the pool: share of pooled
     in-sample z above the threshold, and the pool maximum.
  B. Per-level exceedance on unshifted streams: share of post-baseline z values above
     the threshold, against the share of pool values above it.
  C. The same mechanism with no data at all: iid Gaussian streams of 20 levels,
     calibrated and monitored exactly as above. If inflation appears here, it is a
     property of the procedure, not of these detectors or this shift.
  D. Counterfactual: calibrate on OUT-OF-SAMPLE z from the other runs' unshifted
     panels (resampled alpha = 0 streams of the other runs, standardized on their own
     first 8 levels, levels 9 onward). If the unshifted rate then falls to about the
     target, the in-sample/out-of-sample mismatch is the cause. Coverage under this
     calibration is reported too.

usage: python3 -I analysis_standardized_mechanism.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, cc, REP, INF = nl.pb, nl.rg, nl.cc, nl.REP, nl.INF
from enhanced_ews_pipeline import calibrate_population_threshold
NB = 8; NS = 400; FPR = 0.008


def thr_from_values(vals, n, target, seed):
    """Smallest threshold whose persistence-2 firing rate over iid full-length draws
    of `vals`, counting alarms at level >= NB only, is <= target."""
    rng = np.random.RandomState(seed)
    S = rng.choice(vals, size=(NS, n), replace=True)
    cand = np.sort(np.unique(vals))[::-1]
    best = cand[0]
    for t in cand:
        rate = float((nl.first_alarm(S, t, start=NB) < INF).mean())
        if rate <= target:
            best = t
        else:
            break
    return float(best)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)

    # ---------------- A, B ----------------
    print("A/B. Threshold position and per-level exceedance (standardized, per-detector 0.008)")
    pool_above, null_above, thr_all, pool_max = {d: [] for d, _ in REP}, {d: [] for d, _ in REP}, {d: [] for d, _ in REP}, {d: [] for d, _ in REP}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        for i, r in enumerate(runs):
            tz = cc.thresholds(runs, i, FPR, True)
            m = np.asarray(r["entropy_matrix"]).shape[1]
            rng = np.random.RandomState(5000 + i); idx = rng.randint(m, size=(NS, n, m))
            for d, k in REP:
                pool = np.concatenate([cc.sig(runs[j], k, True)[:NB] for j in range(len(runs)) if j != i])
                pool_above[d].append(float((pool > tz[d]).mean())); pool_max[d].append(float(pool.max()))
                thr_all[d].append(tz[d])
                z = nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2))[:, NB:]
                null_above[d].append(float((z > tz[d]).mean()))
    for d, _ in REP:
        print(f"  {d:12s} threshold median {np.median(thr_all[d]):.2f} (range {min(thr_all[d]):.2f} to {max(thr_all[d]):.2f}); "
              f"pool max median {np.median(pool_max[d]):.2f}; share above threshold: pool (in-sample) "
              f"{np.mean(pool_above[d]):.4f}, unshifted post-baseline (out-of-sample) {np.mean(null_above[d]):.4f}")
    print("  in-sample bound: |z| <= sqrt(7) = 2.65 for 8 values standardized with ddof 0")

    # ---------------- C ----------------
    print("\nC. Pure Gaussian simulation (no data): per replicate, 8 calibration runs and new test streams, 20 iid N(0,1) levels")
    rng = np.random.RandomState(1)
    R = {"exact procedure (in-sample pool, alarms anywhere)": [], "in-sample pool, alarms from level 9 as applied": [],
         "out-of-sample pool (levels 9 on of other runs)": []}
    for rep in range(200):
        runs = rng.normal(size=(8, 20))
        z = (runs - runs[:, :NB].mean(1, keepdims=True)) / runs[:, :NB].std(1, keepdims=True)
        t1 = calibrate_population_threshold(list(z), persistence=2, nominal_fpr=FPR, seed=rep)
        t2 = thr_from_values(z[:, :NB].ravel(), 20, FPR, rep)
        t3 = thr_from_values(z[:, NB:].ravel(), 20, FPR, rep)
        test = rng.normal(size=(NS, 20))
        zt = (test - test[:, :NB].mean(1, keepdims=True)) / test[:, :NB].std(1, keepdims=True)
        for (k, t) in zip(R, (t1, t2, t3)):
            R[k].append(float((nl.first_alarm(zt, t, start=NB) < INF).mean()))
    for k, v in R.items():
        print(f"  {k:52s} realized rate on new streams {np.mean(v):.3f} (target {FPR}); "
              f"three independent detectors about {1 - (1 - np.mean(v)) ** 3:.3f}")

    # ---------------- D ----------------
    print("\nD. Counterfactual: thresholds calibrated on OUT-OF-SAMPLE z (other runs' unshifted streams, levels 9 on)")
    for target in (0.008, 0.002):
        unshifted, warned = [], {}
        for name, (runs, alphas, ua, meta) in data.items():
            n = len(alphas)
            # out-of-sample z of every run's unshifted streams (100 per run, seed 7000 + j)
            oos = {}
            for j, r in enumerate(runs):
                m = np.asarray(r["entropy_matrix"]).shape[1]
                rj = np.random.RandomState(7000 + j); idx = rj.randint(m, size=(100, n, m))
                oos[j] = {d: nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2))[:, NB:].ravel() for d, k in REP}
            for i, r in enumerate(runs):
                thr = {d: thr_from_values(np.concatenate([oos[j][d] for j in range(len(runs)) if j != i]), n, target, i)
                       for d, _ in REP}
                m = np.asarray(r["entropy_matrix"]).shape[1]
                rng = np.random.RandomState(5000 + i); idx = rng.randint(m, size=(NS, n, m))
                null = np.min([nl.first_alarm(nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2)), thr[d], start=NB)
                               for d, k in REP], axis=0)
                unshifted.append(float((null < INF).mean()))
                real = min(int(nl.first_alarm(nl.zn(rg.series(r, k)[None, :]), thr[d], start=NB)[0]) for d, k in REP)
                key = (name, meta[i][0], meta[i][1])
                if key in fail:
                    ic = int(np.argmin(np.abs(alphas - fail[key])))
                    if real < ic:
                        warned[key] = fail[key] - float(alphas[real])
        print(f"  per-detector {target}: unshifted alarm rate {np.mean(unshifted):.3f}; coverage {len(warned)}/19; "
              f"median WLT {np.median(list(warned.values())) if warned else float('nan'):.3f}", flush=True)
    print("  (for reference, in-sample calibration at 0.008: unshifted 0.206, coverage 15/19)")


if __name__ == "__main__":
    main()
