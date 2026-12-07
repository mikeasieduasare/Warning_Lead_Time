"""Alarms on shifted runs that never fail, along each rule's operating curve
(19 Nov 2026, record I39).

The 17 FDA runs that never crossed tau = 0.70 are shifted but not failing. An alarm
there warns of a failure that does not come (within the tested range). For the
primary (calibration-pool) thresholds, this lists, at each per-detector setting of the
operating curves of Figure 7: coverage of the 19 failures and the number of the 17
non-failing runs with an alarm, under alarm availability.

Run through run_availability.py so onsets are alarm levels:
  python3 -I run_availability.py analysis_benign_alarms.py --data <npz dir>
"""
import os, sys, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


pb = _load("pb", "analysis_primary_B.py")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    allkeys = [(nm, m[0], m[1]) for nm, (_, _, _, meta) in data.items() for m in meta]
    nonf = [k for k in allkeys if k not in fail]
    print(f"non-failing runs: {len(nonf)}")
    for label, key, grid in (("family", "fam", pb.FAM_GRID), ("Shell", "shell", pb.SHELL_GRID)):
        for g in grid:
            on = pb.onsets(data, g)
            cov = len(pb.warned(on, fail, key))
            ben = sum(1 for k in nonf if on[k][key] is not None)
            print(f"  {label:6s} per-detector {g:.3f}: warned {cov:2d}/19  non-failing runs alarmed {ben:2d}/17", flush=True)


if __name__ == "__main__":
    main()
