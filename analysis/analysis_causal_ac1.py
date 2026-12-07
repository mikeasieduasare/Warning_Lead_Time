"""Strengthening item 2 (19 Nov 2026): a causal AC1 and the Safety Shell rerun on it.

The stored dynamical indicator (key ac1_detrended) detrends the WHOLE panel-mean
entropy trajectory with a two-sided Gaussian filter (sigma 2, mode nearest) before
the trailing 5-level AC1 window is applied, so the residual at level k uses levels
after k. A deployed monitor cannot do that. Two causal versions are computed here:

  refit   at each level t, the two-sided filter is refitted on levels 0..t only
          (mode nearest), and AC1 is taken on the last 5 residuals of that fit;
          this is what the stored indicator would report if computed in real time.
  onesided  trend_k = sum_{j<=k} w(k-j) x_j / sum w, w(d) = exp(-d^2 / 2 sigma^2),
          residual = x - trend, then the usual trailing 5-level AC1.

Each version replaces ac1_detrended in copies of the runs, and everything downstream
is recomputed unchanged: leave-one-run-out thresholds, Safety Shell onsets, the
calibration-pool surrogate alert rates of the Table 2 path, and the pre-failure
AC1 slope test (share of failures whose AC1 rises before the Critical Failure Point).

Run under alarm availability:
  python3 -I run_availability.py analysis_causal_ac1.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
from math import comb
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


pb = _load("pb", "analysis_primary_B.py")
rg = pb.rg
from enhanced_ews_pipeline import windowed_ews_indicators

W = 5; SIG = 2.0


def ac1_window(res, t):
    w = res[t - W + 1: t + 1]
    return np.corrcoef(w[:-1], w[1:])[0, 1] if np.std(w) > 0 else np.nan


def ac1_refit(x):
    out = np.full(len(x), np.nan)
    for t in range(W - 1, len(x)):
        s = x[: t + 1]
        out[t] = ac1_window(s - gaussian_filter1d(s, SIG, mode="nearest"), t)
    return out


def ac1_onesided(x):
    n = len(x); trend = np.empty(n)
    for k in range(n):
        d = np.arange(k, -1, -1); w = np.exp(-d ** 2 / (2 * SIG ** 2))
        trend[k] = (w * x[: k + 1]).sum() / w.sum()
    res = x - trend; out = np.full(n, np.nan)
    for t in range(W - 1, n):
        out[t] = ac1_window(res, t)
    return out


def slope_rises(ac1, alphas, astar):
    pre = ac1[np.asarray(alphas) < astar]; v = pre[~np.isnan(pre)]
    if len(v) < 4:
        return None
    return bool(np.polyfit(np.arange(len(v)), v, 1)[0] > 0)


def binom_two_sided(k, n):
    p = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return min(1.0, sum(q for q in p if q <= p[k] + 1e-15))


def with_ac1(data, fn):
    out = {}
    for name, (runs, alphas, ua, meta) in data.items():
        new = []
        for r in runs:
            d = dict(r)
            d["ac1_detrended"] = fn(np.asarray(r["entropy_matrix"], float).mean(axis=1))
            new.append(d)
        out[name] = (new, alphas, ua, meta)
    return out


def report(label, data, fail):
    pb._cache.clear()
    print(f"\n=== {label} ===", flush=True)
    for f in (0.05, 0.10):
        on = pb.onsets(data, f)
        sh = pb.warned(on, fail, "shell"); dy = pb.warned(on, fail, "dyn")
        print(f"  per-detector {f:.2f}: Safety Shell warned {len(sh)}/19 "
              f"(median lead {np.median(list(sh.values())) if sh else float('nan'):.3f}); "
              f"AC1 alone warned {len(dy)}/19", flush=True)
        if f == 0.10:
            print("    Shell-warned: " + ", ".join(f"{k[0]} {k[1]} s{k[2]} ({v:.3f})" for k, v in sorted(sh.items())))
    up = ev = 0
    for name, (runs, alphas, ua, meta) in data.items():
        for i, r in enumerate(runs):
            k = (name, meta[i][0], meta[i][1])
            if k in fail:
                s = slope_rises(np.asarray(r["ac1_detrended"], float), alphas, fail[k])
                if s is not None:
                    ev += 1; up += s
    print(f"  pre-failure AC1 slope positive: {up}/{ev}; two-sided sign test p {binom_two_sided(up, ev):.3f}")
    for f in (0.05, 0.10):
        ac = []; shf = []
        for name, (runs, alphas, _, _) in data.items():
            r = rg.experiment_rates(runs, alphas, f, 400)
            ac.append(r["AC1"].mean()); shf.append(r["SafetyShell"].mean())
        print(f"  calibration-pool surrogate alert rate, per-detector {f:.2f}: AC1 {np.mean(ac):.4f}  "
              f"Safety Shell {np.mean(shf):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    worst = max(float(np.nanmax(np.abs(windowed_ews_indicators(np.asarray(r["entropy_matrix"], float).mean(axis=1))["ac1"]
                                       - np.asarray(r["ac1_detrended"], float))))
                for runs, *_ in data.values() for r in runs)
    print(f"CHECK stored ac1_detrended = two-sided recompute (max abs diff {worst:.1e})")
    if worst > 1e-4:
        raise SystemExit("CHECK FAILED")
    # how different are the causal series?
    for nm, fn in (("refit", ac1_refit), ("onesided", ac1_onesided)):
        cors = []
        for runs, *_ in data.values():
            for r in runs:
                x = np.asarray(r["entropy_matrix"], float).mean(axis=1)
                a1, a2 = np.asarray(r["ac1_detrended"], float), fn(x); m = ~np.isnan(a1) & ~np.isnan(a2)
                cors.append(np.corrcoef(a1[m], a2[m])[0, 1])
        print(f"  {nm}: median correlation with stored two-sided AC1 across 36 runs {np.median(cors):.3f}")
    report("STORED (two-sided detrend, as published)", data, fail)
    report("CAUSAL: refit on levels 0..t", with_ac1(data, ac1_refit), fail)
    report("CAUSAL: one-sided Gaussian trend", with_ac1(data, ac1_onesided), fail)


if __name__ == "__main__":
    main()
