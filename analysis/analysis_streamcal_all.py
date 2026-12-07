"""Every alerting rule recalibrated on unshifted streams (19 Nov 2026, record I39).

Calibration-pool thresholds (Section 4.7.4) are set on values resampled
independently from the other runs' early trajectory levels. Record I37 showed that
such a null need not match the data a threshold is applied to. Here every rule is
recalibrated on a null of the same kind as its application: WHOLE unshifted streams.

Null streams. For run j: 20-level streams, each level a new panel resampled with
replacement from run j's own alpha = 0 images (one draw shared by all detectors; AC1
recomputed from the drawn panels). Calibration uses 100 streams per run (seed
7000 + j); evaluation of the held-out run uses its own 400 streams (seed 5000 + i,
as in Section 5.10). For held-out run i, thresholds come only from the other 8 runs'
calibration streams, processed exactly as the rule processes data; a per-detector
threshold is the smallest value at which at most the target share of those streams
alarm. The unshifted alarm rate is then measured on run i's own streams, which did
not enter its threshold, and coverage on the real runs (alarm availability).

Rules
  family       raw scores; earliest of Mahalanobis, energy, MC dropout
  shell        family and AC1 both alarm; alarm at the later of the two
  cusum        z = (x - mu) / sd with mu, sd from the other runs' pooled nominal
               regions as in Section 4.14; kappa 0.5; h stream-calibrated
  std_traj     standardized on the run's own first 8 levels; alarms from level 9
  std_val      standardized on the run's own unshifted panel: m = alpha = 0 panel mean,
               s = its standard error (image SD / sqrt(400)), as computable from
               validation data before deployment; alarms from level 1
  cusum_val    CUSUM (kappa 0.5) on std_val scores; h stream-calibrated

usage: python3 -I analysis_streamcal_all.py --data <npz dir>
"""
import os, sys, json, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, cu, REP, INF = nl.pb, nl.rg, nl.cu, nl.REP, nl.INF
from enhanced_ews_pipeline import windowed_ews_indicators
NB = 8; NCAL = 100; NEV = 400
TARGETS = {"family": [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100],
           "shell": [0.01, 0.02, 0.05, 0.10, 0.20, 0.40],
           "cusum": [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100],
           "std_traj": [0.002, 0.005, 0.010, 0.020, 0.050, 0.100],
           "std_val": [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100],
           "cusum_val": [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100]}


def thr_persist(Z, target, start=0):
    cand = np.sort(np.unique(np.nan_to_num(Z[:, max(start - 1, 0):], nan=-np.inf)))
    cand = cand[np.isfinite(cand)]
    rate = lambda t: float((nl.first_alarm(Z, t, start=start) < INF).mean())
    lo, hi = 0, len(cand) - 1
    if rate(cand[hi]) > target:
        return float(cand[hi])
    while lo < hi:
        mid = (lo + hi) // 2
        if rate(cand[mid]) <= target:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def cusum_stats(Z, start=0):
    s = np.zeros(Z.shape[0]); mx = np.full(Z.shape[0], -np.inf); first = None
    path = np.zeros_like(Z)
    for k in range(Z.shape[1]):
        if k >= start:
            s = np.maximum(0.0, s + Z[:, k] - cu.KAPPA)
        path[:, k] = s
    return path


def h_for(paths, target):
    mx = np.sort(paths.max(axis=1)); N = len(mx)
    k = int(np.floor(target * N))          # allow at most k streams with max > h
    return float(mx[N - k - 1]) if k < N else float(mx[0])


def cusum_alarm(path, h):
    a = path > h
    return np.where(a.any(axis=1), a.argmax(axis=1), INF)


def streams(r, n, nstr, seed):
    m = np.asarray(r["entropy_matrix"]).shape[1]
    rng = np.random.RandomState(seed); idx = rng.randint(m, size=(nstr, n, m))
    S = {d: np.asarray(r[k], float)[0][idx].mean(axis=2) for d, k in REP}
    ent = np.asarray(r["entropy_matrix"], float)[0][idx].mean(axis=2)
    S["AC1"] = np.array([windowed_ews_indicators(e)["ac1"] for e in ent])
    return S


def valstd(r):
    out = {}
    for d, k in REP:
        row = np.asarray(r[k], float)[0]
        out[d] = (row.mean(), row.std() / np.sqrt(len(row)) or 1.0)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    res = {rule: {t: dict(warned={}, rate=[], after=0, nf=0, lvl=[]) for t in ts} for rule, ts in TARGETS.items()}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        cal = {j: streams(r, n, NCAL, 7000 + j) for j, r in enumerate(runs)}
        ev = {i: streams(r, n, NEV, 5000 + i) for i, r in enumerate(runs)}
        vs = {j: valstd(r) for j, r in enumerate(runs)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            ic = int(np.argmin(np.abs(alphas - fail[key]))) if key in fail else None
            oth = [j for j in range(len(runs)) if j != i]
            real = {d: rg.series(r, k)[None, :] for d, k in REP}
            real["AC1"] = rg.series(r, "ac1_detrended")[None, :]

            def record(rule, t, null_alarm, real_alarm):
                o = res[rule][t]; o["rate"].append(float((null_alarm < INF).mean()))
                L = int(real_alarm[0])
                if L < INF:
                    o["lvl"].append(float(alphas[L]))
                    if ic is None:
                        o["nf"] += 1
                if ic is not None:
                    if L < ic:
                        o["warned"][key] = fail[key] - float(alphas[L])
                    elif L < INF:
                        o["after"] += 1

            # family and shell (raw scores)
            for rule in ("family", "shell"):
                for t in TARGETS[rule]:
                    th = {d: thr_persist(np.vstack([cal[j][d] for j in oth]), t) for d in [x for x, _ in REP]}
                    famN = np.min([nl.first_alarm(ev[i][d], th[d]) for d in th], axis=0)
                    famR = np.min([nl.first_alarm(real[d], th[d]) for d in th], axis=0)
                    if rule == "family":
                        record(rule, t, famN, famR); continue
                    ta = thr_persist(np.vstack([cal[j]["AC1"] for j in oth]), t)
                    dN = nl.first_alarm(ev[i]["AC1"], ta); dR = nl.first_alarm(real["AC1"], ta)
                    shN = np.where((famN < INF) & (dN < INF), np.maximum(famN, dN), INF)
                    shR = np.where((famR < INF) & (dR < INF), np.maximum(famR, dR), INF)
                    record(rule, t, shN, shR)
            # pooled-standardized CUSUM (mu, sd as Section 4.14)
            mus = {}
            for d, k in REP:
                pool = np.concatenate([cu.nominal(rg.series(runs[j], k)) for j in oth])
                mus[d] = (pool.mean(), pool.std() if pool.std() > 0 else 1.0)
            for t in TARGETS["cusum"]:
                aN, aR = [], []
                for d, _ in REP:
                    mu, sd = mus[d]
                    h = h_for(cusum_stats(np.vstack([(cal[j][d] - mu) / sd for j in oth])), t)
                    aN.append(cusum_alarm(cusum_stats((ev[i][d] - mu) / sd), h))
                    aR.append(cusum_alarm(cusum_stats((real[d] - mu) / sd), h))
                record("cusum", t, np.min(aN, axis=0), np.min(aR, axis=0))
            # standardized on trajectory baseline
            for t in TARGETS["std_traj"]:
                th = {d: thr_persist(np.vstack([nl.zn(cal[j][d]) for j in oth]), t, start=NB) for d, _ in REP}
                record("std_traj", t, np.min([nl.first_alarm(nl.zn(ev[i][d]), th[d], start=NB) for d in th], axis=0),
                       np.min([nl.first_alarm(nl.zn(real[d]), th[d], start=NB) for d in th], axis=0))
            # standardized on validation (unshifted panel) baseline, threshold and CUSUM
            zc = {j: {d: (cal[j][d] - vs[j][d][0]) / vs[j][d][1] for d, _ in REP} for j in oth}
            zi = {d: (ev[i][d] - vs[i][d][0]) / vs[i][d][1] for d, _ in REP}
            zr = {d: (real[d] - vs[i][d][0]) / vs[i][d][1] for d, _ in REP}
            for t in TARGETS["std_val"]:
                th = {d: thr_persist(np.vstack([zc[j][d] for j in oth]), t) for d, _ in REP}
                record("std_val", t, np.min([nl.first_alarm(zi[d], th[d]) for d in th], axis=0),
                       np.min([nl.first_alarm(zr[d], th[d]) for d in th], axis=0))
            for t in TARGETS["cusum_val"]:
                aN, aR = [], []
                for d, _ in REP:
                    h = h_for(cusum_stats(np.vstack([zc[j][d] for j in oth])), t)
                    aN.append(cusum_alarm(cusum_stats(zi[d]), h)); aR.append(cusum_alarm(cusum_stats(zr[d]), h))
                record("cusum_val", t, np.min(aN, axis=0), np.min(aR, axis=0))
        print(f"  done {name}", flush=True)

    out = {}
    print("\nALL RULES, STREAM-CALIBRATED ON UNSHIFTED STREAMS (held-out run's own streams for the rate)")
    for rule, ts in TARGETS.items():
        print(f"\n{rule}\n  {'target':>7} {'unshifted rate':>15} {'coverage':>9} {'median WLT':>11} {'after a*':>9} {'non-failing alarmed':>20} {'median alarm level':>19}")
        out[rule] = []
        for t in ts:
            o = res[rule][t]; w = list(o["warned"].values())
            rate = float(np.mean(o["rate"]))
            print(f"  {t:7.3f} {rate:15.4f} {len(w):5d}/19 {np.median(w) if w else float('nan'):11.3f} {o['after']:9d} {o['nf']:15d}/17 {np.median(o['lvl']) if o['lvl'] else float('nan'):19.3f}")
            out[rule].append(dict(target=t, rate=rate, coverage=len(w), median_wlt=float(np.median(w)) if w else None,
                                  after=o["after"], nonfailing_alarmed=o["nf"], median_alarm_level=float(np.median(o["lvl"])) if o["lvl"] else None, warned=sorted("|".join(map(str, k)) for k in o["warned"])))
    json.dump(out, open(os.path.join(HERE, "..", "results", "json", "streamcal_all.json"), "w"), indent=1)
    print("\nwrote streamcal_all.json")


if __name__ == "__main__":
    main()
