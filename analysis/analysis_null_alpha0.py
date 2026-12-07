"""Strengthening item 1 (19 Nov 2026): false alarms on truly UNSHIFTED data.

The calibration-pool surrogate alert rate (Table 2 path) resamples nominal-region
values of the OTHER runs, and the nominal region (first 8 levels, alpha <= 0.368)
already contains mild shift. Here, for each held-out run i, the thresholds are
exactly the primary ones (leave-one-run-out, seed = i), and the null trajectories
are built from run i's OWN alpha = 0 per-image scores only:

  for each of 400 surrogate trajectories and each of the 20 levels, a fresh
  400-image panel is drawn with replacement from the alpha = 0 images; the level
  value is the panel mean. One draw of image indices is shared by all detectors,
  so their dependence is preserved. The AC1 series is recomputed from the
  surrogate panel-mean entropy exactly as the stored key (windowed_ews_indicators,
  window 5, two-sided Gaussian detrend sigma 2; gate below).

The null therefore contains panel-sampling variation at zero shift and the held-out
model's own score scale relative to its calibration pool. It contains no shift.

Monitors (alarm availability throughout: an alarm is raised at the second level of
the first 2-level persistent crossing; a CUSUM alarm at the level where S_k > h):
  family raw (per-detector 0.006, 0.010, 0.050), Safety Shell (0.05, 0.10),
  standardized family (0.008; standardized on the trajectory's own first 8 levels,
  first persistent crossing whose alarm level is >= 9th level), CUSUM family
  (kappa 0.5, per-detector 0.005; in-control mean, SD and h exactly as in
  analysis_baselines_cusum_atc.py).

Outputs
  A. unshifted false-alarm rate: share of the 400 null trajectories with any alarm.
  B. shift-attributable warnings: for each confirmed failure the monitor warned,
     p0 = share of null trajectories alarming at or before the real alarm level.
     A warning with p0 <= 0.05 is one the same monitor would rarely have produced
     by that level without shift.

GATES: AC1 recompute; real-run coverage reproduces 9 (family 0.010), 3 (Shell
0.10), 15 (standardized 0.008), 13 (CUSUM 0.005).

usage: python3 -I analysis_null_alpha0.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


pb = _load("pb", "analysis_primary_B.py")
cc = _load("cc", "analysis_calibration_consistent.py")
cu = _load("cu", "analysis_baselines_cusum_atc.py")
rg = pb.rg
from enhanced_ews_pipeline import windowed_ews_indicators

REP = [("Mahalanobis", "mahalanobis_matrix"), ("Energy", "energy_matrix"),
       ("MCDropout", "mc_dropout_var_matrix")]
NS = 400; NB = 8; INF = 10 ** 6


def first_alarm(S, thr, start=0):
    """S (m, n). Index of the alarm (second level) of the first 2-level persistent
    crossing with alarm index >= start; INF if none."""
    if thr is None:
        return np.full(S.shape[0], INF)
    a = np.nan_to_num(S, nan=-np.inf) > thr
    pair = a[:, :-1] & a[:, 1:]                 # pair j -> alarm at j + 1
    pair[:, :max(start - 1, 0)] = False
    has = pair.any(axis=1)
    return np.where(has, pair.argmax(axis=1) + 1, INF)


def zn(S):
    mu = S[:, :NB].mean(axis=1, keepdims=True); sd = S[:, :NB].std(axis=1, keepdims=True)
    return (S - mu) / np.where(sd > 0, sd, 1.0)


def cusum_first(Z, h):
    s = np.zeros(Z.shape[0]); out = np.full(Z.shape[0], INF)
    for k in range(Z.shape[1]):
        s = np.maximum(0.0, s + Z[:, k] - cu.KAPPA)
        out = np.where((out == INF) & (s > h), k, out)
    return out


def monitors(i, runs, n, S, ac1, lo):
    """Alarm indices (m,) for every monitor, given level-value arrays S[d] (m, n)."""
    out = {}
    for f in (0.006, 0.010, 0.050):
        out[f"family {f:.3f}"] = np.min([first_alarm(S[d], lo[f][i][d]) for d, _ in REP], axis=0)
    for f in (0.05, 0.10):
        fam = np.min([first_alarm(S[d], lo[f][i][d]) for d, _ in REP], axis=0)
        dyn = first_alarm(ac1, lo[f][i]["AC1"])
        out[f"Shell {f:.3f}"] = np.where((fam < INF) & (dyn < INF), np.maximum(fam, dyn), INF)
    tz = cc.thresholds(runs, i, 0.008, True)
    out["standardized 0.008"] = np.min([first_alarm(zn(S[d]), tz[d], start=NB) for d, _ in REP], axis=0)
    others = [runs[j] for j in range(len(runs)) if j != i]
    rngh = np.random.RandomState(i); c = []
    for d, k in REP:
        pool = np.concatenate([cu.nominal(rg.series(o, k)) for o in others])
        mu, sd = pool.mean(), pool.std(); sd = sd if sd > 0 else 1.0
        pz = np.concatenate([(cu.nominal(rg.series(o, k)) - mu) / sd for o in others])
        h = cu.calibrate_h(pz, n, 0.005, rngh)
        c.append(cusum_first((S[d] - mu) / sd, h))
    out["CUSUM 0.005"] = np.min(c, axis=0)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)

    worst = 0.0
    for name, (runs, alphas, ua, meta) in data.items():
        for r in runs:
            ac = windowed_ews_indicators(np.asarray(r["entropy_matrix"], float).mean(axis=1))["ac1"]
            worst = max(worst, float(np.nanmax(np.abs(ac - rg.series(r, "ac1_detrended")))))
    print(f"GATE AC1 recompute max abs diff {worst:.2e} (stored keys are float32)  "
          f"{'PASS' if worst < 1e-4 else 'FAIL'}")
    if worst >= 1e-4:
        raise SystemExit("gate failed")

    rate, warned = {}, {}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            real = monitors(i, runs, n, {d: rg.series(r, k)[None, :] for d, k in REP},
                            rg.series(r, "ac1_detrended")[None, :], lo)
            m = np.asarray(r["entropy_matrix"]).shape[1]
            rng = np.random.RandomState(5000 + i)
            idx = rng.randint(m, size=(NS, n, m))
            S = {d: np.asarray(r[k], float)[0][idx].mean(axis=2) for d, k in REP}
            ent = np.asarray(r["entropy_matrix"], float)[0][idx].mean(axis=2)
            ac1 = np.array([windowed_ews_indicators(e)["ac1"] for e in ent])
            null = monitors(i, runs, n, S, ac1, lo)
            for mon in null:
                rate.setdefault(mon, {}).setdefault(name, []).append(float((null[mon] < INF).mean()))
                if key in fail:
                    ic = int(np.argmin(np.abs(alphas - fail[key])))
                    L = int(real[mon][0])
                    if L < ic:
                        warned.setdefault(mon, {})[key] = (fail[key] - alphas[L],
                                                           float((null[mon] <= L).mean()), L)
        print(f"  done {name}", flush=True)

    expect = {"family 0.010": 9, "Shell 0.100": 3, "standardized 0.008": 15, "CUSUM 0.005": 13}
    print("\nGATES (real-run coverage, alarm availability)")
    for mon, e in expect.items():
        got = len(warned.get(mon, {}))
        print(f"  {'PASS' if got == e else 'FAIL'}  {mon}: {got}/19 (expected {e})")
        if got != e:
            raise SystemExit("gate failed")

    print("\nA. FALSE-ALARM RATE ON UNSHIFTED (alpha = 0) PANELS, 20 levels, 400 null trajectories per run")
    for mon, d in rate.items():
        allv = np.concatenate([np.array(v) for v in d.values()])
        print(f"  {mon:20s} mean {allv.mean():.4f}  median run {np.median(allv):.4f}  "
              f"runs >0.05: {int((allv > 0.05).sum())}/36  runs = 1.0: {int((allv >= 1).sum())}/36")
        print("        " + "  ".join(f"{k} {np.mean(v):.4f}" for k, v in d.items()))

    print("\nB. SHIFT-ATTRIBUTABLE WARNINGS (p0 = null share alarming at or before the real alarm level)")
    for mon in rate:
        w = warned.get(mon, {})
        p = np.array([v[1] for v in w.values()]) if w else np.array([])
        ok = {k: v for k, v in w.items() if v[1] <= 0.05}
        leads = [v[0] for v in ok.values()]
        print(f"  {mon:20s} warned {len(w):2d}/19; p0 <= 0.05: {len(ok):2d}/19; p0 <= 0.01: "
              f"{int((p <= 0.01).sum()):2d}/19; median lead of p0<=0.05 warnings "
              f"{(np.median(leads) if leads else float('nan')):.3f}")
    for mon in ("family 0.010", "standardized 0.008", "CUSUM 0.005", "Shell 0.100"):
        print(f"\n  {mon}: failure, alarm level index, lead, p0")
        for k, v in sorted(warned.get(mon, {}).items()):
            print(f"    {str(k):46s} {v[2]:2d}  {v[0]:.3f}  {v[1]:.3f}")


if __name__ == "__main__":
    main()
