"""Strengthening item 5 (19 Nov 2026): CUSUM on per-run standardized scores.

Combines the two changes that each raised coverage: sequential accumulation
(CUSUM) and per-run standardization (Section 5.8.1). Everything is prespecified
before looking at results: kappa = 0.5 (as for the pooled CUSUM), baseline = the
run's own first 8 levels (alpha <= 0.368), as for standardized calibration.

For run i and detector d, z_k = (x_k - m_i) / s_i with m_i, s_i the mean and SD of
run i's first 8 levels. The CUSUM S_k = max(0, S_{k-1} + z_k - kappa) starts at the
9th level (S_7 = 0), so no alarm can be raised inside the baseline. h is the
smallest value whose firing rate on 400 surrogates of length 12 (iid resampling of
the other runs' standardized nominal values, seed = held-out index) is <= the
per-detector target. Family = earliest of Mahalanobis, energy and MC dropout.

Reported per target:
  calibration-pool surrogate alert rate (joint resampling across detectors, as
  for the pooled CUSUM), coverage under alarm availability, median Warning Lead
  Time; and, from the unshifted alpha = 0 null of item 1, the unshifted
  false-alarm rate and the number of warnings with p0 <= 0.05.

usage: python3 -I analysis_standardized_cusum.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, cu, REP, INF = nl.pb, nl.rg, nl.cu, nl.REP, nl.INF
NB = 8; NS = 400; KAPPA = 0.5
TARGETS = [0.002, 0.005, 0.010, 0.020, 0.050]


def zself(v):
    v = np.asarray(v, float); b = v[:NB]; sd = b.std()
    return (v - b.mean()) / (sd if sd > 0 else 1.0)


def cusum_first_from(Z, h, start=NB):
    """Z (m, n). First index k >= start with S_k > h, S reset to 0 before start."""
    s = np.zeros(Z.shape[0]); out = np.full(Z.shape[0], INF)
    for k in range(start, Z.shape[1]):
        s = np.maximum(0.0, s + Z[:, k] - KAPPA)
        out = np.where((out == INF) & (s > h), k, out)
    return out


def calibrate_h(pool, length, target, rng):
    sur = []
    for _ in range(NS):
        s = 0.0; m = 0.0
        for x in rng.choice(pool, size=length, replace=True):
            s = max(0.0, s + x - KAPPA); m = max(m, s)
        sur.append(m)
    sur = np.sort(sur); k = int(np.ceil((1 - target) * NS)) - 1
    return float(sur[min(max(k, 0), NS - 1)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    print("STANDARDIZED CUSUM (kappa 0.5, baseline 8 levels, monitoring from the 9th level)")
    print(f"  {'per-det':>8} {'pool FAR':>9} {'coverage':>9} {'median WLT':>11} {'unshifted FAR':>14} "
          f"{'p0<=0.05':>9}")
    for target in TARGETS:
        warned, fars, nulls, attrib = {}, [], [], 0
        for name, (runs, alphas, ua, meta) in data.items():
            n = len(alphas)
            for i, r in enumerate(runs):
                key = (name, meta[i][0], meta[i][1])
                others = [runs[j] for j in range(len(runs)) if j != i]
                rng = np.random.RandomState(i)
                pz, hs = {}, {}
                for d, k in REP:
                    pz[d] = [zself(rg.series(o, k))[:NB] for o in others]
                    hs[d] = calibrate_h(np.concatenate(pz[d]), n - NB, target, rng)
                real = np.min([cusum_first_from(zself(rg.series(r, k))[None, :], hs[d]) for d, k in REP], axis=0)[0]
                # unshifted alpha = 0 null (same construction and seed as item 1)
                m = np.asarray(r["entropy_matrix"]).shape[1]
                rn = np.random.RandomState(5000 + i); idx = rn.randint(m, size=(NS, n, m))
                null = np.min([cusum_first_from(nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2)), hs[d])
                               for d, k in REP], axis=0)
                nulls.append(float((null < INF).mean()))
                if key in fail:
                    ic = int(np.argmin(np.abs(alphas - fail[key])))
                    if real < ic:
                        warned[key] = fail[key] - alphas[int(real)]
                        attrib += float((null <= real).mean()) <= 0.05
                # joint calibration-pool surrogate alert rate (family), as for the pooled CUSUM
                rng2 = np.random.RandomState(1000 + i); fires = 0
                for _ in range(NS):
                    rp = rng2.randint(len(others), size=n - NB)
                    ix = rng2.randint(NB, size=n - NB)
                    hit = False
                    for d, _k in REP:
                        z = np.array([pz[d][q][j] for q, j in zip(rp, ix)])
                        s = 0.0
                        for x in z:
                            s = max(0.0, s + x - KAPPA)
                            if s > hs[d]:
                                hit = True; break
                        if hit:
                            break
                    fires += hit
                fars.append(fires / NS)
        leads = list(warned.values())
        print(f"  {target:8.3f} {np.mean(fars):9.4f} {len(warned):5d}/19 "
              f"{(np.median(leads) if leads else float('nan')):11.3f} {np.mean(nulls):14.4f} {attrib:5d}/19",
              flush=True)


if __name__ == "__main__":
    main()
