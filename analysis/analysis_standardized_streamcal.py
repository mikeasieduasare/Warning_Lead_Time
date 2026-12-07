"""Standardized calibration with a correctly matched null (19 Nov 2026, record I39).

The pitfall (I37): thresholds were calibrated on each other run's baseline levels
standardized in-sample (bounded, unit variance) and on values resampled
independently, but applied to post-baseline, out-of-sample values that share one
baseline estimate. Simulation showed both parts matter and that calibrating on
WHOLE out-of-sample streams restores the nominal rate exactly (C4: 0.0080 at 0.008).

Fix: for held-out run i, the calibration null is the other 8 runs' unshifted
streams (100 per run, each level a new panel resampled from that run's alpha = 0
images, seeds 7000 + j), each standardized on its own first 8 levels, with alarms
counted from level 9 exactly as applied. The per-detector threshold is the smallest
value at which at most the target share of these streams alarm. Nothing from run i
enters its threshold. Evaluated: coverage and median Warning Lead Time on the real
runs, and the unshifted alarm rate on run i's own 400 null streams (seed 5000 + i,
as everywhere else). Targets swept to give an operating curve against the unshifted
alarm rate; the pooled representation family and CUSUM are listed at the rates
already reported (null_alpha0.out, master_table.out).

usage: python3 -I analysis_standardized_streamcal.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, REP, INF = nl.pb, nl.rg, nl.REP, nl.INF
NB = 8; NS = 400; NCAL = 100
TARGETS = [0.002, 0.005, 0.010, 0.020, 0.050]


def stream_threshold(Z, target):
    """Smallest threshold t such that the share of streams in Z (m, n) with an alarm
    (2-level persistence, alarm level >= NB) is <= target."""
    cand = np.sort(np.unique(Z[:, NB - 1:]))
    lo, hi = 0, len(cand) - 1
    rate = lambda t: float((nl.first_alarm(Z, t, start=NB) < INF).mean())
    if rate(cand[hi]) > target:
        return float(cand[hi])
    while lo < hi:                      # rate is non-increasing in t
        mid = (lo + hi) // 2
        if rate(cand[mid]) <= target:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    out = {t: dict(warned={}, rate=[], after=0) for t in TARGETS}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        cal = {}
        for j, r in enumerate(runs):
            m = np.asarray(r["entropy_matrix"]).shape[1]
            rj = np.random.RandomState(7000 + j); idx = rj.randint(m, size=(NCAL, n, m))
            cal[j] = {d: nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2)) for d, k in REP}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            m = np.asarray(r["entropy_matrix"]).shape[1]
            rng = np.random.RandomState(5000 + i); idx = rng.randint(m, size=(NS, n, m))
            null_z = {d: nl.zn(np.asarray(r[k], float)[0][idx].mean(axis=2)) for d, k in REP}
            real_z = {d: nl.zn(rg.series(r, k)[None, :]) for d, k in REP}
            ic = int(np.argmin(np.abs(alphas - fail[key]))) if key in fail else None
            for t in TARGETS:
                thr = {d: stream_threshold(np.vstack([cal[j][d] for j in range(len(runs)) if j != i]), t)
                       for d, _ in REP}
                nullA = np.min([nl.first_alarm(null_z[d], thr[d], start=NB) for d, _ in REP], axis=0)
                out[t]["rate"].append(float((nullA < INF).mean()))
                L = min(int(nl.first_alarm(real_z[d], thr[d], start=NB)[0]) for d, _ in REP)
                if ic is not None:
                    if L < ic:
                        out[t]["warned"][key] = fail[key] - float(alphas[L])
                    elif L < INF:
                        out[t]["after"] += 1
        print(f"  done {name}", flush=True)
    print("\nSTANDARDIZED, stream-level out-of-sample calibration (per-detector target; family = earliest of 3)")
    print(f"  {'target':>7} {'unshifted alarm rate':>21} {'coverage':>9} {'median WLT':>11} {'alarmed only after a*':>22}")
    for t in TARGETS:
        o = out[t]; w = list(o["warned"].values())
        print(f"  {t:7.3f} {np.mean(o['rate']):21.4f} {len(w):5d}/19 {np.median(w) if w else float('nan'):11.3f} {o['after']:22d}")
    print("\nFor comparison (unshifted alarm rate, coverage): representation family point A 0.085, 9/19; "
          "point B 0.107, 9/19; per-detector 0.05 0.154, 13/19; CUSUM 0.005 0.499, 13/19; "
          "standardized in-sample 0.206, 15/19; Safety Shell 0.0002, 3/19 (null_alpha0.out).")


if __name__ == "__main__":
    main()
