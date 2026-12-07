"""Edit 2 Section 5.8.1 on ONE threshold realization (record I13, option B).

Compares pooled-LORO (the paper's scheme) with znorm-LORO (each run standardized
by its own nominal-region mean and SD), with every threshold calibrated exactly as
the primary analysis does it (calibrate_population_threshold, seed = held-out
index, persistence 2, 400 calibration surrogates) and every false-alarm rate
measured exactly as Table 2 does it (joint surrogates, seed = held-out index +
offset, pools of the other runs, AC1 from the stored ac1_detrended key).

Coverage and false-alarm rate therefore describe one detector in each scheme.

GATES:
  * pooled-LORO thresholds equal calibrate_leave_one_out_thresholds exactly, for
    every run and detector, at every candidate rate;
  * pooled-LORO coverage at per-detector 0.010 is 11/19 (analysis_primary_B);
  * pooled-LORO false-alarm rate for FDA-radiography, offset 0, equals the Table 2
    path (analysis_matched_uncertainty.experiment_rates) to 1e-12.

usage:
  python3 analysis_calibration_consistent.py --data D --mode coverage --candidates 0.006,...
  python3 analysis_calibration_consistent.py --data D --mode far --scheme znorm-LORO \
          --candidates 0.009 --offsets 0,100,200
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


rg = _load("rg", "analysis_table2_regenerate.py")
mu = _load("mu", "analysis_matched_uncertainty.py")
far = _load("far", "analysis_calibration_far.py")
aud = mu.aud
from enhanced_ews_pipeline import (calibrate_population_threshold, calibrate_leave_one_out_thresholds,
                                   false_alarm_rate_analysis, apply_onset_threshold,
                                   detect_persistent_failure)

REP = [("Mahalanobis", "mahalanobis_matrix", "mahalanobis"),
       ("Energy", "energy_matrix", "energy"),
       ("MCDropout", "mc_dropout_var_matrix", "mc_dropout")]


def sig(run, key, z):
    v = rg.series(run, key)
    return far.znorm(v) if z else v


def thresholds(runs, i, fpr, z):
    others = [runs[j] for j in range(len(runs)) if j != i]
    return {d: calibrate_population_threshold([sig(r, k, z) for r in others],
                                              persistence=aud.PERSISTENCE, nominal_fpr=fpr, seed=i)
            for d, k, _ in REP}


def coverage(data, scheme, fpr, gate_thresholds=False):
    z = scheme == "znorm-LORO"; cov = conf = 0; leads = []
    for name, (runs, alphas, ua, meta) in data.items():
        lo = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr) if gate_thresholds else None
        for i, r in enumerate(runs):
            thr = thresholds(runs, i, fpr, z)
            if lo is not None:
                for d in thr:
                    if thr[d] != lo[i][d]:
                        raise SystemExit(f"GATE FAILED: threshold {name} run {i} {d}: {thr[d]} vs {lo[i][d]}")
            f = detect_persistent_failure(alphas, aud.perf_curve(r, ua), aud.TAU, aud.PERSISTENCE)
            if not f["sustained"]:
                continue
            conf += 1; a_star = float(alphas[f["idx"]]); best = None
            for d, k, _ in REP:
                o = apply_onset_threshold(alphas, sig(r, k, z), thr[d], persistence=aud.PERSISTENCE)
                if o["detection_method"] == "calibrated_threshold_crossing":
                    a = float(o["alpha_ews"]); best = a if best is None else min(best, a)
            if best is not None and best < a_star:
                cov += 1; leads.append(a_star - best)
    return conf, cov, leads


def family_far(runs, alphas, fpr, n_surr, offset, z):
    lo_all = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr)
    rates = []
    for i, run in enumerate(runs):
        others = [j for j in range(len(runs)) if j != i]
        pools, signals = {}, {}
        for spec in rg.SPECS:
            nm, key = spec[0], spec[1]; sk = rg.SIGNAL_KEY[nm]
            zz = z and sk in ("mahalanobis", "energy", "mc_dropout")
            pools[sk] = [sig(runs[j], key, zz) for j in others]
            signals[sk] = sig(run, key, zz)
        thr = dict(lo_all[i]); thr.update(thresholds(runs, i, fpr, z))
        res = false_alarm_rate_analysis(alphas, signals, n_surrogates=n_surr, seed=i + offset,
                                        persistence=aud.PERSISTENCE, nominal_fpr=fpr,
                                        calibrated_thresholds=thr, signal_pools=pools)
        rates.append(res["SingleFamilyRepresentation"])
    return float(np.mean(rates))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["coverage", "far", "gate"], required=True)
    ap.add_argument("--scheme", default="znorm-LORO")
    ap.add_argument("--candidates", default="0.010")
    ap.add_argument("--offsets", default="0")
    ap.add_argument("--surrogates", type=int, default=400)
    a = ap.parse_args()
    data = aud.load(a.data)
    cands = [float(x) for x in a.candidates.split(",")]
    offs = [int(x) for x in a.offsets.split(",")]

    if a.mode == "gate":
        conf, cov, leads = coverage(data, "pooled-LORO", 0.010, gate_thresholds=True)
        print(f"pooled-LORO thresholds identical to primary at 0.010: PASS; coverage {cov}/{conf}"
              f" {'PASS' if (cov, conf) == (11, 19) else 'FAIL'}", flush=True)
        runs, alphas, _, _ = data["FDA-radiography"]
        x = family_far(runs, alphas, 0.010, a.surrogates, 0, False)
        y = mu.experiment_rates(runs, alphas, 0.010, a.surrogates, 0)["SingleFamilyRepresentation"]
        print(f"FDA-radiography FAR offset 0: this script {x:.6f}  Table 2 path {y:.6f}  "
              f"{'PASS' if abs(x - y) < 1e-12 else 'FAIL'}", flush=True)
        return 0 if (cov, conf) == (11, 19) and abs(x - y) < 1e-12 else 1

    if a.mode == "coverage":
        for sch in ("pooled-LORO", "znorm-LORO"):
            for c in cands:
                conf, cov, leads = coverage(data, sch, c)
                print(f"{sch:12} {c:.3f}  coverage {cov}/{conf}  median lead {np.median(leads):.3f}", flush=True)
        return 0

    z = a.scheme == "znorm-LORO"
    for c in cands:
        per = [float(np.mean([family_far(runs, alphas, c, a.surrogates, o, z)
                              for runs, alphas, _, _ in data.values()])) for o in offs]
        print(f"{a.scheme:12} {c:.3f}  FAR mean {np.mean(per):.5f}  per offset {np.round(per, 5)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
