"""Edit 2 Section 5.8.2 stress test on the PRIMARY-ANALYSIS threshold seeding (record I13/I14).

analysis_mahalanobis_epsilon.py was run on audit seeding (seed 0 for every fold).
This re-runs Parts 2 and 3 unchanged, except that each held-out run's threshold
is calibrated with seed = held-out index, exactly as
calibrate_leave_one_out_thresholds does it, at the option-B family point
(per-detector 0.010).

GATES (abort on failure):
  * every fold's three representation thresholds equal
    calibrate_leave_one_out_thresholds(runs, SPECS, nominal_fpr=0.010);
  * baseline coverage 11/19 (analysis_primary_B, option B).

usage: python3 analysis_maha_eps_primary.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


me = _load("me", "analysis_mahalanobis_epsilon.py")
rg = _load("rg", "analysis_table2_regenerate.py")
cal, aud = me.cal, me.aud
from enhanced_ews_pipeline import (calibrate_population_threshold, apply_onset_threshold,
                                   calibrate_leave_one_out_thresholds)

FPR = 0.010
cal.FPR = FPR
LOG = []


def evaluate_seeded(scheme, runs, alphas, meta):
    assert scheme == "pooled-LORO"
    onsets, thr_log = [], {pk: [] for pk in aud.POOL_KEY.values()}
    for ho in range(len(runs)):
        idx = cal.pools_for(scheme, runs, meta, ho)
        first, fold = None, []
        for k, pk in aud.POOL_KEY.items():
            pool = [cal.sig(runs[j], k) for j in idx]
            v = cal.sig(runs[ho], k)
            t = calibrate_population_threshold(pool, persistence=aud.PERSISTENCE,
                                               nominal_fpr=FPR, seed=ho)
            fold.append(float(t)); thr_log[pk].append(float(t))
            o = apply_onset_threshold(alphas, v, t, persistence=aud.PERSISTENCE, nominal_fpr=FPR)
            a = o["alpha_ews"] if o["detection_method"] == "calibrated_threshold_crossing" else None
            if a is not None and (first is None or a < first):
                first = a
        LOG.append(sorted(fold))
        onsets.append(first)
    return onsets, thr_log


cal.evaluate = evaluate_seeded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--fmax", default="0.01,0.05,0.10")
    a = ap.parse_args()
    data = aud.load(a.data)

    print(f"Mahalanobis epsilon stress test on PRIMARY threshold seeding, per-detector {FPR:.3f}\n")
    LOG.clear()
    base = me.coverage(data)
    got = list(LOG)
    want = []
    for name, (runs, alphas, ua, meta) in data.items():
        lo = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=FPR)
        for i in range(len(runs)):
            want.append(sorted(float(lo[i][d]) for d in ("Mahalanobis", "Energy", "MCDropout")))
    same = len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))
    print(f"GATE thresholds identical to primary analysis ({len(want)} folds x 3): {'PASS' if same else 'FAIL'}")
    print(f"GATE baseline coverage {base[1]}/{base[0]} (expect 11/19): "
          f"{'PASS' if (base[1], base[0]) == (11, 19) else 'FAIL'}", flush=True)
    if not same or (base[1], base[0]) != (11, 19):
        return 1
    print(f"baseline median lead {np.median(base[2]):.3f}")
    me.part2(data, base)
    worst = me.part3(data, base, [float(x) for x in a.fmax.split(",")], a.repeats)
    print(f"\nRESULT worst case {worst}/{base[0]} against {base[1]}/{base[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
