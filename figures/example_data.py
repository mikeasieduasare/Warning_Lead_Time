"""Collect per-run series, LORO thresholds (family 0.010, Shell 0.10), alarm levels
and failure points for the worked-example figure. Writes example_runs.npz-like json."""
import sys, os, json, importlib.util, numpy as np
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis")
sys.path.insert(0, A); sys.path.insert(0, os.path.join(A, "..", "src"))
s = importlib.util.spec_from_file_location("pb", os.path.join(A, "analysis_primary_B.py"))
pb = importlib.util.module_from_spec(s); s.loader.exec_module(pb)
data = pb.aud.load(sys.argv[1])
fail = pb.failures(data)
res = {}
for fpr, tag in ((0.010, "fam"), (0.10, "shell")):
    for name, (runs, alphas, ua, meta) in data.items():
        lo = pb.thresholds(name, runs, fpr)
        for i, r in enumerate(runs):
            key = f"{name}|{meta[i][0]}|{meta[i][1]}"
            d = res.setdefault(key, {"alphas": list(map(float, alphas)),
                                     "perf": list(map(float, pb.aud.perf_curve(r, ua))),
                                     "uses_auroc": bool(ua),
                                     "a_star": fail.get((name, meta[i][0], meta[i][1]))})
            ser = {k: list(map(float, pb.rg.series(r, k))) for k in
                   ("mahalanobis_matrix", "energy_matrix", "mc_dropout_var_matrix", "ac1_detrended")}
            d["series"] = ser
            on = {dn: pb.onset(alphas, pb.rg.series(r, k), lo[i][dn]) for dn, k in pb.REP}
            dyn = pb.onset(alphas, pb.rg.series(r, "ac1_detrended"), lo[i]["AC1"])
            d[tag] = {"thr": {k: float(v) for k, v in lo[i].items() if np.isscalar(v)},
                      "onsets": on, "dyn": dyn}
json.dump(res, open(sys.argv[2], "w"))
for k, d in res.items():
    if d["a_star"] is None: continue
    st = 1/19
    f = [v for v in d["fam"]["onsets"].values() if v is not None]
    fa = min(f) + st if f else None
    s_on = [v for v in d["shell"]["onsets"].values() if v is not None]
    sdyn = d["shell"]["dyn"]
    sa = (max(min(s_on), sdyn) + st) if (s_on and sdyn is not None) else None
    print(k, "a*=%.3f" % d["a_star"], "fam_alarm", None if fa is None else round(fa,3),
          "shell_alarm", None if sa is None else round(sa,3), "fam_on", {a: (None if b is None else round(b,3)) for a,b in d["fam"]["onsets"].items()})
