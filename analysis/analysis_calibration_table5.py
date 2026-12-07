"""Table 5 on the primary seeding (record I13): threshold CV for pooled-, arch- and
znorm-LORO at per-detector 0.010, arch-LORO coverage, and arch-LORO false-alarm
rate (offset 0) on the Table 2 path. Thresholds: calibrate_population_threshold,
seed = held-out index, as the primary analysis. Pooled thresholds are gated against
calibrate_leave_one_out_thresholds (exact)."""
import os, sys, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
s = importlib.util.spec_from_file_location("cc", os.path.join(HERE, "analysis_calibration_consistent.py"))
cc = importlib.util.module_from_spec(s); s.loader.exec_module(cc)
rg, aud, far = cc.rg, cc.aud, cc.far
from enhanced_ews_pipeline import (calibrate_population_threshold, calibrate_leave_one_out_thresholds,
                                   false_alarm_rate_analysis, apply_onset_threshold, detect_persistent_failure)
D = sys.argv[1]; FPR = 0.010
data = aud.load(D)

def pool_idx(scheme, meta, i, n):
    return [j for j in range(n) if j != i and (scheme != "arch-LORO" or meta[j][0] == meta[i][0])]

def thr(scheme, runs, meta, i):
    z = scheme == "znorm-LORO"
    idx = pool_idx(scheme, meta, i, len(runs))
    return {d: calibrate_population_threshold([cc.sig(runs[j], k, z) for j in idx],
                                              persistence=aud.PERSISTENCE, nominal_fpr=FPR, seed=i)
            for d, k, _ in cc.REP}

print(f"THRESHOLD CV across 9 folds, per-detector {FPR}, primary seeding")
cvr = {s_: [] for s_ in ("pooled-LORO", "arch-LORO", "znorm-LORO")}
for name, (runs, alphas, ua, meta) in data.items():
    lo = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=FPR)
    T = {s_: [thr(s_, runs, meta, i) for i in range(len(runs))] for s_ in cvr}
    assert all(T["pooled-LORO"][i][d] == lo[i][d] for i in range(len(runs)) for d in T["pooled-LORO"][i]), "gate"
    for d, _, _ in cc.REP:
        row = []
        for s_ in cvr:
            v = np.array([T[s_][i][d] for i in range(len(runs))]); cv = v.std() / abs(v.mean()); cvr[s_].append(cv)
            row.append(f"{s_} {cv:.3f}")
        print(f"  {name:22}{d:12}" + "   ".join(row), flush=True)
for s_, v in cvr.items():
    print(f"  {s_:12} CV range {min(v):.3f} to {max(v):.3f}")
print("  gate: pooled thresholds identical to primary: PASS")

conf = cov = 0; leads = []
for name, (runs, alphas, ua, meta) in data.items():
    for i, r in enumerate(runs):
        f = detect_persistent_failure(alphas, aud.perf_curve(r, ua), aud.TAU, aud.PERSISTENCE)
        if not f["sustained"]: continue
        conf += 1; a_star = float(alphas[f["idx"]]); t = thr("arch-LORO", runs, meta, i); best = None
        for d, k, _ in cc.REP:
            o = apply_onset_threshold(alphas, cc.sig(r, k, False), t[d], persistence=aud.PERSISTENCE)
            if o["detection_method"] == "calibrated_threshold_crossing":
                best = float(o["alpha_ews"]) if best is None else min(best, float(o["alpha_ews"]))
        if best is not None and best < a_star: cov += 1; leads.append(a_star - best)
print(f"\narch-LORO coverage {cov}/{conf}, median lead {np.median(leads):.3f}", flush=True)

print("arch-LORO family false-alarm rate, offset 0, Table 2 path:")
for name, (runs, alphas, ua, meta) in data.items():
    lo = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=FPR); rates = []
    for i, run in enumerate(runs):
        idx = pool_idx("arch-LORO", meta, i, len(runs))
        pools = {rg.SIGNAL_KEY[sp[0]]: [rg.series(runs[j], sp[1]) for j in idx] for sp in rg.SPECS}
        sigs = {rg.SIGNAL_KEY[sp[0]]: rg.series(run, sp[1]) for sp in rg.SPECS}
        th = dict(lo[i]); th.update(thr("arch-LORO", runs, meta, i))
        rates.append(false_alarm_rate_analysis(alphas, sigs, n_surrogates=400, seed=i, persistence=aud.PERSISTENCE,
                     nominal_fpr=FPR, calibrated_thresholds=th, signal_pools=pools)["SingleFamilyRepresentation"])
    print(f"  {name:22} {np.mean(rates):.5f}", flush=True)
