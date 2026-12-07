"""Review response (19 Nov 2026): monitor coverage on the FDA failures alone at tau = 0.80.

At tau = 0.70 the FDA experiments contribute 1 of 19 confirmed failures; at tau = 0.80
they contribute 13 (7 radiography, 6 histopathology). This reports, for each rule
of the main comparison, how many of those 13 FDA failures it warned (alarm
availability, primary leave-one-run-out thresholds, alarms from
analysis_null_alpha0.monitors), with median Warning Lead Time, and the same for the
18 linear-blend failures at tau = 0.80 for comparison.

GATE: all-experiment tau = 0.80 counts reproduce Table 5 (Shell 0.05 2/31, family
point B 16/31).

usage: python3 -I analysis_fda_tau080.py --data <npz dir>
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
MON = ["family 0.010", "Shell 0.050", "Shell 0.100", "CUSUM 0.005", "standardized 0.008"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data, 0.80, 0.80)
    res = {m: {"FDA": [], "Linear": []} for m in MON}; n = {"FDA": 0, "Linear": 0}
    per = {}
    for name, (runs, alphas, ua, meta) in data.items():
        grp = name.split("-")[0]
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            if key not in fail:
                continue
            n[grp] += 1; per.setdefault(name, [0, {m: 0 for m in MON}]); per[name][0] += 1
            real = nl.monitors(i, runs, len(alphas), {d: rg.series(r, k)[None, :] for d, k in REP},
                               rg.series(r, "ac1_detrended")[None, :], lo)
            ic = int(np.argmin(np.abs(alphas - fail[key])))
            for m in MON:
                L = int(real[m][0])
                if L < ic:
                    res[m][grp].append(fail[key] - float(alphas[L])); per[name][1][m] += 1
    tot = {m: len(res[m]["FDA"]) + len(res[m]["Linear"]) for m in MON}
    print(f"confirmed failures at tau 0.80: FDA {n['FDA']}, linear {n['Linear']}, total {sum(n.values())}")
    ok = (tot["Shell 0.050"], tot["family 0.010"], sum(n.values())) == (2, 16, 31)
    print(f"GATE all-experiment Shell 0.05 {tot['Shell 0.050']}/31, family B {tot['family 0.010']}/31: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("CHECK FAILED")
    for m in MON:
        for g in ("FDA", "Linear"):
            v = res[m][g]
            print(f"  {m:20s} {g:6s} warned {len(v):2d}/{n[g]}  median WLT {np.median(v) if v else float('nan'):.3f}")
    print("per experiment (warned / failed):")
    for name, (k, d) in per.items():
        print(f"  {name:22s} {k:2d} failures  " + "  ".join(f"{m} {c}" for m, c in d.items()))


if __name__ == "__main__":
    main()
