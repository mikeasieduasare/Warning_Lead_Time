"""PI audit (19 Nov 2026): false-alarm rates evaluated on the HELD-OUT run's own
nominal region instead of the calibration pool.

Table 2 builds each held-out run's no-degradation surrogates from the same eight
runs that calibrated its thresholds (calibration-pool surrogate alert rate). Here
the thresholds are unchanged (primary LORO, seed = held-out index) but the
surrogates are drawn only from the held-out run's own first 40% of levels.
Caveat printed with the result: that region spans alpha = 0 to 0.368, so it
contains shifted observations and is not a pure no-degradation null.

usage: python3 -I analysis_far_heldout_nominal.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rg = _load("rg", "analysis_table2_regenerate.py")
aud = _load("mu", "analysis_matched_uncertainty.py").aud
from enhanced_ews_pipeline import calibrate_leave_one_out_thresholds, false_alarm_rate_analysis

def rates(runs, alphas, fpr, heldout_only):
    loro = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr)
    acc = {}
    for i, run in enumerate(runs):
        pool_ids = [i] if heldout_only else [j for j in range(len(runs)) if j != i]
        pools, signals = {}, {}
        for spec in rg.SPECS:
            name, key = spec[0], spec[1]; sk = rg.SIGNAL_KEY[name]
            pools[sk] = [rg.series(runs[j], key) for j in pool_ids]
            signals[sk] = rg.series(run, key)
        f = false_alarm_rate_analysis(alphas, signals, n_surrogates=400, seed=i,
                                      persistence=aud.PERSISTENCE, nominal_fpr=fpr,
                                      calibrated_thresholds=loro[i], signal_pools=pools)
        for k, v in f.items(): acc.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = aud.load(a.data)
    for label, fpr, key in [("family", 0.010, "SingleFamilyRepresentation"),
                            ("Shell", 0.10, "SafetyShell"), ("Shell", 0.05, "SafetyShell")]:
        pool = []; held = []
        for name, (runs, alphas, _, _) in data.items():
            p = rates(runs, alphas, fpr, False)[key]; h = rates(runs, alphas, fpr, True)[key]
            pool.append(p); held.append(h)
            print(f"{label:6s} per-detector {fpr:.3f} {name:26s} pool {p:.4f}  held-out {h:.4f}", flush=True)
        print(f"{label:6s} per-detector {fpr:.3f} MEAN  pool {np.mean(pool):.4f}  held-out {np.mean(held):.4f}\n", flush=True)
    print("CAVEAT: held-out nominal region = first 40% of levels (alpha 0 to 0.368), which already contains shift.")
if __name__ == "__main__":
    main()
