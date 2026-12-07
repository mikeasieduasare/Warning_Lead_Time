"""Tolerated-band sweep (20 Nov 2026, record I44): from shift detector to failure monitor.

Proposition under test (Section 3, new). If a detector score increases with shift
intensity within a run, and its threshold is calibrated on a null drawn from the
band of shift intensities [0, a_tol] treated as tolerable, then the alarm is raised
only once the shift has passed about a_tol, so Warning Lead Time <= a* - a_tol up to
noise, and lowering a_tol buys lead only by alarming earlier on shift that may never
cause failure. a_tol = 0 is the unshifted null of Section 5.12 (a change detector).

Null streams for band m (levels 0..m-1, a_tol = alphas[m-1]): 20-level streams in
which each level is a fresh 400-image panel, resampled with replacement from the
images of one level drawn uniformly from the band (one draw of level and images
shared by all detectors; AC1 recomputed). Calibration: 100 streams per other run
(seed 7000 + 100 m + j); thresholds are stream-level, as in Section 5.12, so every
band is calibrated the same way and m = 1 reproduces the unshifted null.

Rules: raw representation family (pooled thresholds); representation detectors
standardized on the run's own unshifted panel (validation baseline: alpha = 0 mean
and standard error, Section 5.12); Safety Shell (raw family and AC1). Per-detector
target 0.01. Reported per band: coverage, median WLT, alarms in the 17 runs that
never failed, median alarm level, unshifted alarm rate (the run's own alpha = 0
streams, seed 5000 + i), and the share of alarms in failed runs raised below a_tol.

usage: python3 -I analysis_tolerance_band.py --data <npz dir>
"""
import os, sys, json, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


sc = _load("sc", "analysis_streamcal_all.py")
nl, pb, rg, REP, INF = sc.nl, sc.pb, sc.rg, sc.REP, sc.INF
from enhanced_ews_pipeline import windowed_ews_indicators
NCAL = 100; NEV = 400; TARGET = 0.01; BANDS = [1, 2, 3, 4, 5, 6, 7, 8]
DETS = [d for d, _ in REP]


def band_streams(r, n, m, nstr, seed):
    nimg = np.asarray(r["entropy_matrix"]).shape[1]
    rng = np.random.RandomState(seed)
    lvl = rng.randint(m, size=(nstr, n))                   # band level per stream level
    idx = rng.randint(nimg, size=(nstr, n, nimg))
    S = {}
    for d, k in REP + [("ENT", "entropy_matrix")]:
        M = np.asarray(r[k], float)                        # (levels, images)
        S[d] = M[lvl[:, :, None], idx].mean(axis=2)
    S["AC1"] = np.array([windowed_ews_indicators(e)["ac1"] for e in S.pop("ENT")])
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    rules = ["family", "std_val", "shell"]
    res = {r: {m: dict(warned={}, nf=0, lvl=[], rate=[], below=0, alarms_failed=0) for m in BANDS} for r in rules}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        ev = {i: sc.streams(r, n, NEV, 5000 + i) for i, r in enumerate(runs)}
        vs = {j: sc.valstd(r) for j, r in enumerate(runs)}
        for m in BANDS:
            atol = float(alphas[m - 1])
            cal = {j: band_streams(r, n, m, NCAL, 7000 + 100 * m + j) for j, r in enumerate(runs)}
            for i, r in enumerate(runs):
                key = (name, meta[i][0], meta[i][1])
                ic = int(np.argmin(np.abs(alphas - fail[key]))) if key in fail else None
                oth = [j for j in range(len(runs)) if j != i]
                real = {d: rg.series(r, k)[None, :] for d, k in REP}
                real["AC1"] = rg.series(r, "ac1_detrended")[None, :]

                def record(rule, nullA, realA):
                    o = res[rule][m]; o["rate"].append(float((nullA < INF).mean()))
                    L = int(realA[0])
                    if L < INF:
                        o["lvl"].append(float(alphas[L]))
                        if ic is None:
                            o["nf"] += 1
                        else:
                            o["alarms_failed"] += 1; o["below"] += float(alphas[L]) < atol - 1e-9
                    if ic is not None and L < ic:
                        o["warned"][key] = fail[key] - float(alphas[L])

                th = {d: sc.thr_persist(np.vstack([cal[j][d] for j in oth]), TARGET) for d in DETS}
                famN = np.min([nl.first_alarm(ev[i][d], th[d]) for d in DETS], axis=0)
                famR = np.min([nl.first_alarm(real[d], th[d]) for d in DETS], axis=0)
                record("family", famN, famR)
                ta = sc.thr_persist(np.vstack([cal[j]["AC1"] for j in oth]), TARGET)
                dN = nl.first_alarm(ev[i]["AC1"], ta); dR = nl.first_alarm(real["AC1"], ta)
                record("shell", np.where((famN < INF) & (dN < INF), np.maximum(famN, dN), INF),
                       np.where((famR < INF) & (dR < INF), np.maximum(famR, dR), INF))
                zc = {d: np.vstack([(cal[j][d] - vs[j][d][0]) / vs[j][d][1] for j in oth]) for d in DETS}
                tz = {d: sc.thr_persist(zc[d], TARGET) for d in DETS}
                record("std_val",
                       np.min([nl.first_alarm((ev[i][d] - vs[i][d][0]) / vs[i][d][1], tz[d]) for d in DETS], axis=0),
                       np.min([nl.first_alarm((real[d] - vs[i][d][0]) / vs[i][d][1], tz[d]) for d in DETS], axis=0))
            print(f"  {name} band m={m} (a_tol {atol:.3f}) done", flush=True)
    a0 = list(data.values())[0][1]
    out = {}
    for rule in rules:
        print(f"\n{rule}  (per-detector target {TARGET})")
        print(f"  {'a_tol':>6} {'coverage':>9} {'median WLT':>11} {'non-failing alarmed':>20} {'median alarm a':>15} "
              f"{'unshifted rate':>15} {'alarms below a_tol (failed runs)':>33}")
        out[rule] = []
        for m in BANDS:
            o = res[rule][m]; w = list(o["warned"].values()); atol = float(a0[m - 1])
            row = dict(a_tol=atol, coverage=len(w), median_wlt=float(np.median(w)) if w else None,
                       nonfailing=o["nf"], median_alarm=float(np.median(o["lvl"])) if o["lvl"] else None,
                       unshifted_rate=float(np.mean(o["rate"])), below=int(o["below"]), alarms_failed=o["alarms_failed"],
                       max_wlt_minus_bound=float(max([v - (fail[k] - atol) for k, v in o["warned"].items()], default=float("nan"))))
            out[rule].append(row)
            print(f"  {atol:6.3f} {len(w):5d}/19 {row['median_wlt'] if w else float('nan'):11.3f} {o['nf']:16d}/17 "
                  f"{row['median_alarm'] if o['lvl'] else float('nan'):15.3f} {row['unshifted_rate']:15.4f} "
                  f"{int(o['below']):17d}/{o['alarms_failed']}")
    json.dump(out, open(os.path.join(HERE, "..", "results", "json", "tolerance_band.json"), "w"), indent=1)
    print("\nwrote tolerance_band.json")


if __name__ == "__main__":
    main()
