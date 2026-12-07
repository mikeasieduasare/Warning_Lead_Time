"""Strengthening item 7 (19 Nov 2026): how many erroneous predictions were issued
after the monitor had already raised its alarm.

Warning Lead Time says whether an alarm came before failure; this asks what that is
worth in predictions. Every misclassified panel image at every level is counted
(correct_matrix == 0; one image per level is one prediction). Two quantities:

  A. post-failure errors in failed runs: of all errors at levels >= alpha*, the
     share that occurred in runs whose alarm was raised strictly before alpha*
     (errors a warned operator could have withheld);
  B. shift-attributable errors in all 36 runs: errors in excess of the run's own
     alpha = 0 error count, at each level (max(0, e_k - e_0)), and the share of
     them issued at or after the level at which the alarm was raised.

Alarm levels: analysis_null_alpha0.monitors on the real series (alarm
availability; gates there reproduce 9 / 3 / 15 / 13).

usage: python3 -I analysis_errors_after_alarm.py --data <npz dir>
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
MON = ["family 0.010", "CUSUM 0.005", "standardized 0.008", "Shell 0.100"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    A = {m: [0, 0] for m in MON}; B = {m: [0.0, 0.0] for m in MON}
    Bexp = {}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            real = nl.monitors(i, runs, n, {d: rg.series(r, k)[None, :] for d, k in REP},
                               rg.series(r, "ac1_detrended")[None, :], lo)
            err = (1 - np.asarray(r["correct_matrix"], float)).sum(axis=1)   # errors per level
            excess = np.maximum(0.0, err - err[0])
            for m in MON:
                L = int(real[m][0])
                if key in fail:
                    ic = int(np.argmin(np.abs(alphas - fail[key])))
                    post = err[ic:].sum(); A[m][1] += post
                    if L < ic:
                        A[m][0] += post
                B[m][1] += excess.sum()
                after = excess[L:].sum() if L < INF else 0.0
                B[m][0] += after
                Bexp.setdefault((m, name), [0.0, 0.0])
                Bexp[(m, name)][0] += after; Bexp[(m, name)][1] += excess.sum()
    print("A. ERRORS AT OR AFTER THE CRITICAL FAILURE POINT (19 failed runs)")
    for m in MON:
        print(f"  {m:20s} preceded by an alarm: {int(A[m][0]):6d} of {int(A[m][1]):6d}  ({A[m][0] / A[m][1]:.3f})")
    print("\nB. SHIFT-ATTRIBUTABLE ERRORS (excess over the run's alpha = 0 errors), ALL 36 RUNS")
    for m in MON:
        print(f"  {m:20s} issued at or after the alarm: {B[m][0]:8.0f} of {B[m][1]:8.0f}  ({B[m][0] / B[m][1]:.3f})")
        print("        " + "  ".join(f"{nm} {Bexp[(m, nm)][0] / max(Bexp[(m, nm)][1], 1):.3f}" for nm in data))


if __name__ == "__main__":
    main()
