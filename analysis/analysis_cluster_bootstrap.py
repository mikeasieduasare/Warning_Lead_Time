"""Strengthening item 4 (19 Nov 2026): dependence-respecting confidence intervals.

The 36 runs are not independent: within an imaging domain, each (architecture,
seed) model is evaluated under both shift mechanisms (FDA and linear blending), so
the two runs of one model share weights and test panel. The unit of resampling is
therefore the model: 18 clusters (domain x architecture x seed), each carrying its
two runs. Clusters are resampled with replacement (10,000 resamples, seed 0);
alarms and Critical Failure Points are held fixed at their primary values
(thresholds are not refitted), so the intervals reflect sampling of models, not
recalibration.

Reported, with 95% percentile intervals:
  * share of confirmed failures warned, per monitor;
  * paired differences in that share against the Safety Shell;
  * median and mean Warning Lead Time of warned failures.

usage: python3 -I analysis_cluster_bootstrap.py --data <npz dir>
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
MON = ["family 0.010", "Shell 0.100", "CUSUM 0.005", "standardized 0.008", "family 0.006", "Shell 0.050"]
NB = 10000


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f"[{np.percentile(x, 2.5):.3f}, {np.percentile(x, 97.5):.3f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    clusters = {}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas); dom = name.split("-")[1]
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            if key not in fail:
                continue
            real = nl.monitors(i, runs, n, {d: rg.series(r, k)[None, :] for d, k in REP},
                               rg.series(r, "ac1_detrended")[None, :], lo)
            ic = int(np.argmin(np.abs(alphas - fail[key])))
            lead = {m: (fail[key] - float(alphas[int(real[m][0])]) if real[m][0] < ic else np.nan) for m in MON}
            clusters.setdefault((dom, meta[i][0], meta[i][1]), []).append(lead)
    allc = sorted({(nm.split("-")[1], m[0], m[1]) for nm, (_, _, _, meta) in data.items() for m in meta})
    print(f"clusters (domain x architecture x seed): {len(allc)}; containing a confirmed failure: "
          f"{len(clusters)}; failures {sum(len(v) for v in clusters.values())}")
    assert len(allc) == 18 and sum(len(v) for v in clusters.values()) == 19

    def stats(cl_list):
        L = [l for c in cl_list for l in clusters.get(c, [])]
        if not L:
            return None
        out = {}
        for m in MON:
            v = np.array([l[m] for l in L]); w = v[~np.isnan(v)]
            out[m] = (len(w) / len(v), np.median(w) if len(w) else np.nan, w.mean() if len(w) else np.nan)
        return out

    obs = stats(allc)
    rng = np.random.RandomState(0); boot = []
    for _ in range(NB):
        s = stats([allc[j] for j in rng.randint(len(allc), size=len(allc))])
        if s is not None:
            boot.append(s)
    print(f"bootstrap resamples with at least one failure: {len(boot)}/{NB}\n")
    print(f"  {'monitor':20s} {'share warned':>13s} {'95% CI':>17s}   {'median WLT':>10s} {'95% CI':>17s}   "
          f"{'mean WLT':>8s} {'95% CI':>17s}")
    for m in MON:
        print(f"  {m:20s} {obs[m][0]:13.3f} {ci([b[m][0] for b in boot]):>17s}   {obs[m][1]:10.3f} "
              f"{ci([b[m][1] for b in boot]):>17s}   {obs[m][2]:8.3f} {ci([b[m][2] for b in boot]):>17s}")
    print("\n  paired difference in share warned (95% CI; share of resamples <= 0)")
    for m, ref in (("family 0.010", "Shell 0.100"), ("family 0.006", "Shell 0.050"),
                   ("CUSUM 0.005", "Shell 0.100"), ("standardized 0.008", "Shell 0.100"),
                   ("standardized 0.008", "family 0.010"), ("CUSUM 0.005", "family 0.010")):
        d = np.array([b[m][0] - b[ref][0] for b in boot])
        print(f"    {m} - {ref}: {obs[m][0] - obs[ref][0]:+.3f} {ci(d)}  P(<=0) {np.mean(d <= 0):.4f}")


if __name__ == "__main__":
    main()
