"""Strengthening item 8 (19 Nov 2026): how many calibration runs are needed.

The primary thresholds for held-out run i pool the other 8 runs of its experiment.
Here run i's representation-family thresholds (per-detector 0.010, point B) are
calibrated on k randomly chosen other runs, k = 2, 4, 6, 8 (5 random subsets for
k < 8, the same subsets for every run index position, seed 0; k = 8 is the primary
pool). Everything else is unchanged: calibrate_population_threshold, seed = i,
persistence 2.

For each k: coverage of the 19 failures under alarm availability, median Warning
Lead Time, and the calibration-pool surrogate alert rate measured on the FULL
8-run pool (so the false-alarm rate of a small-pool threshold is judged against
the same data as the primary one). Reported as mean and range over subsets.

usage: python3 -I analysis_pool_size.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, REP, INF = nl.pb, nl.rg, nl.REP, nl.INF
from enhanced_ews_pipeline import calibrate_population_threshold, false_alarm_rate_analysis

FPR = 0.010; NSUB = 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    rng = np.random.RandomState(0)
    subsets = {k: [rng.choice(8, size=k, replace=False) for _ in range(NSUB)] for k in (2, 4, 6)}
    subsets[8] = [np.arange(8)]
    for k in (2, 4, 6, 8):
        covs, meds, fars = [], [], []
        for sub in subsets[k]:
            warned = {}; far = []
            for name, (runs, alphas, ua, meta) in data.items():
                lo = pb.thresholds(name, runs, FPR)
                for i, r in enumerate(runs):
                    others = [j for j in range(len(runs)) if j != i]
                    chosen = [others[q] for q in sub]
                    thr = {d: calibrate_population_threshold([rg.series(runs[j], key) for j in chosen],
                                                             persistence=pb.aud.PERSISTENCE,
                                                             nominal_fpr=FPR, seed=i)
                           for d, key in REP}
                    if k == 8:
                        for d in thr:
                            if thr[d] != lo[i][d]:
                                raise SystemExit(f"CHECK FAILED: k=8 threshold differs from primary {name} {i} {d}")
                    al = [nl.first_alarm(rg.series(r, key)[None, :], thr[d])[0] for d, key in REP]
                    L = min(al); kk = (name, meta[i][0], meta[i][1])
                    if kk in fail:
                        ic = int(np.argmin(np.abs(alphas - fail[kk])))
                        if L < ic:
                            warned[kk] = fail[kk] - alphas[int(L)]
                    pools, signals = {}, {}
                    for spec in rg.SPECS:
                        nm, key = spec[0], spec[1]; sk = rg.SIGNAL_KEY[nm]
                        pools[sk] = [rg.series(runs[j], key) for j in others]
                        signals[sk] = rg.series(r, key)
                    t = dict(lo[i]); t.update(thr)
                    res = false_alarm_rate_analysis(alphas, signals, n_surrogates=400, seed=i,
                                                    persistence=pb.aud.PERSISTENCE, nominal_fpr=FPR,
                                                    calibrated_thresholds=t, signal_pools=pools)
                    far.append(res["SingleFamilyRepresentation"])
            covs.append(len(warned)); meds.append(np.median(list(warned.values())) if warned else np.nan)
            fars.append(float(np.mean(far)))
            print(f"  k={k} subset {list(sub)}: coverage {len(warned)}/19, median WLT {meds[-1]:.3f}, "
                  f"full-pool surrogate alert rate {fars[-1]:.4f}", flush=True)
        print(f"k={k}: coverage mean {np.mean(covs):.1f} (range {min(covs)}-{max(covs)}); median WLT "
              f"{np.nanmean(meds):.3f}; surrogate alert rate mean {np.mean(fars):.4f} "
              f"(range {min(fars):.4f}-{max(fars):.4f})\n", flush=True)


if __name__ == "__main__":
    main()
