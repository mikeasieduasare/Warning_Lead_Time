"""Strengthening item 3 (19 Nov 2026): conventional detection delay against Warning
Lead Time, side by side, for the same monitors on the same runs.

Detection delay (the change-detection convention) is measured from the onset of
shift, alpha = 0, to the alarm: delay = alpha_alarm. It is defined for every run
whose monitor alarms, whether or not the model ever fails. Warning Lead Time is
measured to the Critical Failure Point: WLT = alpha* - alpha_alarm, defined only for
runs that fail, positive only if the alarm precedes the failure.

Alarm levels come from analysis_null_alpha0.monitors on the real series (alarm
availability; gates there reproduce 9 / 3 / 15 / 13).

usage: python3 -I analysis_delay_vs_wlt.py --data <npz dir>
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
MON = ["family 0.010", "Shell 0.100", "CUSUM 0.005", "standardized 0.008"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    rows = []   # (experiment, arch, seed, failed, alpha*, {mon: alpha_alarm or None})
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            real = nl.monitors(i, runs, n, {d: rg.series(r, k)[None, :] for d, k in REP},
                               rg.series(r, "ac1_detrended")[None, :], lo)
            key = (name, meta[i][0], meta[i][1])
            al = {m: (float(alphas[int(real[m][0])]) if real[m][0] < INF else None) for m in MON}
            rows.append((name, meta[i][0], meta[i][1], key in fail, fail.get(key), al))

    print("PER MONITOR, all 36 runs")
    print(f"  {'monitor':20s} {'alarmed':>8s} {'median delay':>13s} | {'failed runs':>11s}: "
          f"{'warned':>7s} {'after a*':>8s} {'none':>5s} {'median WLT':>11s} | non-failing runs alarmed")
    for m in MON:
        alarmed = [r[5][m] for r in rows if r[5][m] is not None]
        fr = [r for r in rows if r[3]]; nf = [r for r in rows if not r[3]]
        warn = [r[4] - r[5][m] for r in fr if r[5][m] is not None and r[5][m] < r[4]]
        late = [r for r in fr if r[5][m] is not None and r[5][m] >= r[4]]
        none = [r for r in fr if r[5][m] is None]
        nfa = [r[5][m] for r in nf if r[5][m] is not None]
        print(f"  {m:20s} {len(alarmed):4d}/36 {np.median(alarmed):13.3f} | {len(fr):11d}: {len(warn):7d} "
              f"{len(late):8d} {len(none):5d} {np.median(warn) if warn else float('nan'):11.3f} | "
              f"{len(nfa)}/{len(nf)} (median delay {np.median(nfa) if nfa else float('nan'):.3f})")

    print("\nRANKINGS")
    dl = {m: np.median([r[5][m] for r in rows if r[5][m] is not None]) for m in MON}
    cov = {m: sum(1 for r in rows if r[3] and r[5][m] is not None and r[5][m] < r[4]) for m in MON}
    print("  by median detection delay (shorter first): " + " < ".join(f"{m} ({dl[m]:.3f})" for m in sorted(MON, key=dl.get)))
    print("  by failures warned (more first):           " + " > ".join(f"{m} ({cov[m]})" for m in sorted(MON, key=lambda m: -cov[m])))

    print("\nPER EXPERIMENT AND ARCHITECTURE (family 0.010 | CUSUM 0.005 | Shell 0.100): "
          "median delay over alarmed runs; failures warned / failed; median WLT of warned")
    for name in data:
        for arch in ("ResNet18", "DenseNet121", "ViT_B16"):
            g = [r for r in rows if r[0] == name and r[1] == arch]
            cells = []
            for m in ("family 0.010", "CUSUM 0.005", "Shell 0.100"):
                al = [r[5][m] for r in g if r[5][m] is not None]
                w = [r[4] - r[5][m] for r in g if r[3] and r[5][m] is not None and r[5][m] < r[4]]
                cells.append(f"delay {np.median(al) if al else float('nan'):.3f} ({len(al)}/3) "
                             f"WLT {np.median(w) if w else float('nan'):.3f} ({len(w)}/{sum(r[3] for r in g)})")
            astar = [r[4] for r in g if r[3]]
            print(f"  {name:22s} {arch:12s} a* {np.median(astar) if astar else float('nan'):.3f}  " + " | ".join(cells))

    fr = [r for r in rows if r[3]]
    for m in ("family 0.010", "CUSUM 0.005"):
        pairs = [(r[5][m], r[4] - r[5][m]) for r in fr if r[5][m] is not None]
        d, w = np.array(pairs).T
        from scipy.stats import spearmanr
        astar = [r[4] for r in fr if r[5][m] is not None]
        print(f"\n  {m}: across failed runs with an alarm (n={len(d)}), Spearman(delay, WLT) "
              f"{spearmanr(d, w)[0]:.3f}; Spearman(a*, WLT) {spearmanr(astar, w)[0]:.3f}")

if __name__ == "__main__":
    main()
