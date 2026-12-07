"""Established monitoring comparators evaluated with the study's own criteria
(PI audit 19 Nov 2026; R1 comment 1 and R4 comment 9).

1. CUSUM (Page 1954), the standard sequential change detector, applied to each
   representation-based detector score (Mahalanobis, energy, MC-dropout) and as a
   family (earliest alarm of the three). In-control mean and SD for held-out run i
   come from the pooled nominal regions (first 40% of levels) of the other runs of
   the experiment, exactly the data the primary thresholds use. With
   z_k = (x_k - mu) / sd, S_k = max(0, S_{k-1} + z_k - kappa), kappa = 0.5, the
   alarm is the first level with S_k > h. h is the smallest value whose firing
   rate on 400 full-length surrogates (iid resampling of the pooled nominal values,
   seed = held-out index) is <= the per-detector target. A CUSUM alarm is raised at
   the level where S_k crosses h, so no persistence step is added.
2. ATC (average thresholded confidence; Garg et al. 2022), an estimator of accuracy
   from unlabeled data. For each run the confidence threshold t is set on the
   labeled alpha = 0 panel so that the share of maximum-softmax confidences above t
   equals the accuracy there; the estimate at level k is the share of that level's
   confidences above t. The alarm rule is the paper's: the estimate falls below the
   acceptability threshold 0.70 at two consecutive levels, raised at the second.
   For the histopathology experiments, whose failure criterion is AUROC, ATC
   still estimates accuracy, which is how such an estimator would be deployed.

Every alarm counts as a warning only if it is raised at a level strictly before
the Critical Failure Point (alarm availability). False-alarm rates are
calibration-pool surrogate alert rates: for held-out run i, 400 surrogates drawn
jointly (same (run, level) pairs across detectors) from the other runs' nominal
regions; for ATC, from the other runs' nominal-region ATC estimates.

usage: python3 -I analysis_baselines_cusum_atc.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


pb = _load("pb", "analysis_primary_B.py")
rg = pb.rg
REP = [("Mahalanobis", "mahalanobis_matrix"), ("Energy", "energy_matrix"), ("MCDropout", "mc_dropout_var_matrix")]
BASE = 0.4; KAPPA = 0.5; NSUR = 400; TAU = 0.70


def nominal(v):
    v = np.asarray(v, float); return v[:max(4, int(len(v) * BASE))]


def cusum(z):
    s, out = 0.0, []
    for x in z:
        s = max(0.0, s + x - KAPPA); out.append(s)
    return np.array(out)


def first_cross(s, h):
    w = np.where(s > h)[0]
    return int(w[0]) if len(w) else None


def calibrate_h(pool_z, n, target, rng):
    sur = [cusum(rng.choice(pool_z, size=n, replace=True)).max() for _ in range(NSUR)]
    sur = np.sort(sur)
    # smallest h with P(max S > h) <= target
    k = int(np.ceil((1 - target) * NSUR)) - 1
    return float(sur[min(max(k, 0), NSUR - 1)])


def atc_series(run):
    m = np.asarray(run["msp_matrix"], float); c = np.asarray(run["correct_matrix"], float)
    acc0 = c[0].mean(); t = np.quantile(m[0], 1 - acc0)
    return (m > t).mean(axis=1)


def persist_alarm(below, pers=2):
    for i in range(len(below) - pers + 1):
        if np.all(below[i:i + pers]):
            return i + pers - 1
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    assert len(fail) == 19
    keys_all = []
    for name, (runs, alphas, ua, meta) in data.items():
        keys_all += [(name, meta[i][0], meta[i][1]) for i in range(len(runs))]

    print("CUSUM (kappa 0.5), family = earliest of Mahalanobis, energy, MC-dropout")
    print(f"  {'per-det':>8} {'family FAR':>11} {'coverage':>9} {'median lead':>12}  per detector coverage")
    for target in [0.002, 0.005, 0.010, 0.020, 0.050]:
        warned, det_cov, fars = {}, {d: 0 for d, _ in REP}, []
        for name, (runs, alphas, ua, meta) in data.items():
            n = len(alphas)
            for i, r in enumerate(runs):
                key = (name, meta[i][0], meta[i][1])
                others = [runs[j] for j in range(len(runs)) if j != i]
                rng = np.random.RandomState(i)
                pz, hs, alarms = {}, {}, {}
                for d, k in REP:
                    pool = np.concatenate([nominal(rg.series(o, k)) for o in others])
                    mu, sd = pool.mean(), pool.std()
                    sd = sd if sd > 0 else 1.0
                    pz[d] = [(nominal(rg.series(o, k)) - mu) / sd for o in others]
                    hs[d] = calibrate_h(np.concatenate(pz[d]), n, target, rng)
                    alarms[d] = first_cross(cusum((rg.series(r, k) - mu) / sd), hs[d])
                fam = [x for x in alarms.values() if x is not None]
                fam = min(fam) if fam else None
                if key in fail:
                    ic = int(np.argmin(np.abs(alphas - fail[key])))
                    if fam is not None and fam < ic:
                        warned[key] = fail[key] - alphas[fam]
                    for d in alarms:
                        if alarms[d] is not None and alarms[d] < ic:
                            det_cov[d] += 1
                # joint calibration-pool surrogate FAR for the family
                rng2 = np.random.RandomState(1000 + i)
                fires = 0
                lens = [len(x) for x in pz[REP[0][0]]]
                for _ in range(NSUR):
                    rp = rng2.randint(len(lens), size=n)
                    ix = [rng2.randint(lens[q]) for q in rp]
                    hit = False
                    for d, _k in REP:
                        z = np.array([pz[d][q][j] for q, j in zip(rp, ix)])
                        if cusum(z).max() > hs[d]:
                            hit = True; break
                    fires += hit
                fars.append(fires / NSUR)
        leads = list(warned.values())
        print(f"  {target:8.3f} {np.mean(fars):11.4f} {len(warned):5d}/19 "
              f"{(np.median(leads) if leads else float('nan')):12.3f}  "
              + "  ".join(f"{d} {c}/19" for d, c in det_cov.items()), flush=True)

    print("\nATC (Garg et al. 2022), alarm when estimated accuracy < 0.70 at two consecutive levels")
    warned, est_err, fars = {}, [], []
    per_exp = {}
    for name, (runs, alphas, ua, meta) in data.items():
        series = [atc_series(r) for r in runs]
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            s = series[i]
            al = persist_alarm(s < TAU)
            if key in fail:
                ic = int(np.argmin(np.abs(alphas - fail[key])))
                if al is not None and al < ic:
                    warned[key] = fail[key] - alphas[al]
                per_exp.setdefault(name, [0, 0]); per_exp[name][1] += 1
                if al is not None and al < ic:
                    per_exp[name][0] += 1
            if not ua:
                est_err.append(np.abs(s - np.asarray(r["correct_matrix"], float).mean(axis=1)).mean())
            others = [series[j] for j in range(len(runs)) if j != i]
            pool = [nominal(x) for x in others]
            rng = np.random.RandomState(i)
            fires = 0
            for _ in range(NSUR):
                rp = rng.randint(len(pool), size=len(alphas))
                z = np.array([pool[q][rng.randint(len(pool[q]))] for q in rp])
                fires += persist_alarm(z < TAU) is not None
            fars.append(fires / NSUR)
    leads = list(warned.values())
    print(f"  coverage {len(warned)}/19, median lead "
          f"{(np.median(leads) if leads else float('nan')):.3f}; calibration-pool surrogate alert rate "
          f"{np.mean(fars):.4f}")
    print("  per experiment (warned / confirmed): " + "; ".join(f"{k} {v[0]}/{v[1]}" for k, v in per_exp.items()))
    print(f"  ATC mean absolute error against measured accuracy, radiography runs: {np.mean(est_err):.3f}")
    print("  warned failures: " + ", ".join(f"{k[0]} {k[1]} s{k[2]} ({v:.3f})" for k, v in warned.items()))


if __name__ == "__main__":
    main()
