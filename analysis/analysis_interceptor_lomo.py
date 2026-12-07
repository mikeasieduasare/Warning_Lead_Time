"""Monitor-and-interceptor design procedure, leave-one-MODEL-out sensitivity
(22 Nov 2026, record I51; PI review item 2). Identical to analysis_interceptor.py
except that, when choosing the band for held-out trajectory i, the selection set
also excludes i's companion trajectory: the other shift mechanism applied to the
same domain, architecture and seed (which may share i's trained model). Thresholds
are unchanged: they are pooled within an experiment, so a companion never entered them.

Original description follows.
Monitor-and-interceptor design procedure, tested leave-one-run-out
(20 Nov 2026, record I44; Section 5.13).

The interceptor: once the monitor's alarm is raised, every later prediction is
routed to human review instead of being issued. For one run with alarm level L and
Critical Failure Point a* (index ic):
  intercepted post-failure errors = misclassified predictions at levels >= max(L, ic)
  routed share = share of the run's predictions issued at levels >= L
(one prediction per panel image per level; levels stand in for time, which assumes
equal case volume per level, Section 3.3).

The monitor: representation detectors standardized on the model's own unshifted
panel (validation baseline), thresholds calibrated on tolerated-band null streams of
the other runs (analysis_tolerance_band.py), per-detector target 0.01. Each run's
alarm at each band is computed with thresholds from which that run is excluded.

Design procedure (prespecified): for held-out run i, choose the widest tolerated
band (largest a_tol, latest alarm, least routing) such that, pooled over the
confirmed failures of all OTHER runs, the interceptor would have caught at least a
target share q of their post-failure errors. Apply that band to run i. Nothing
about run i's labels or failure enters its design. q = 0.80, 0.90, 0.95.

Reported for the held-out runs: share of post-failure errors intercepted (pooled
over the 19 failed runs), routed share of predictions in failed and in never-failing
runs, share of routed predictions that were errors, and the bands chosen; fixed
bands 0 and 0.368 are given for comparison.

usage: python3 -I analysis_interceptor.py --data <npz dir>
"""
import os, sys, json, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


tb = _load("tb", "analysis_tolerance_band.py")
sc, nl, pb, rg, REP, INF = tb.sc, tb.nl, tb.pb, tb.rg, tb.REP, tb.INF
DETS = tb.DETS; BANDS = tb.BANDS; NCAL = tb.NCAL; TARGET = tb.TARGET
QS = [0.80, 0.90, 0.95]


def domain(name):
    n = name.lower()
    return "histo" if ("histo" in n or "exp2" in n) else "radio"


def same_model(a, b):
    return a != b and domain(a[0]) == domain(b[0]) and a[1:] == b[1:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    runs_info = []      # (key, err per level, ic or None, n, alarms {m: L})
    alphas0 = None
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas); alphas0 = alphas
        vs = {j: sc.valstd(r) for j, r in enumerate(runs)}
        alarms = {i: {} for i in range(len(runs))}
        for m in BANDS:
            cal = {j: tb.band_streams(r, n, m, NCAL, 7000 + 100 * m + j) for j, r in enumerate(runs)}
            for i, r in enumerate(runs):
                oth = [j for j in range(len(runs)) if j != i]
                tz = {d: sc.thr_persist(np.vstack([(cal[j][d] - vs[j][d][0]) / vs[j][d][1] for j in oth]), TARGET)
                      for d in DETS}
                alarms[i][m] = int(min(nl.first_alarm(((rg.series(r, k) - vs[i][d][0]) / vs[i][d][1])[None, :],
                                                      tz[d])[0] for d, k in REP))
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            err = (1 - np.asarray(r["correct_matrix"], float)).sum(axis=1)
            ic = int(np.argmin(np.abs(alphas - fail[key]))) if key in fail else None
            runs_info.append((key, err, ic, n, alarms[i]))
        print(f"  done {name}", flush=True)

    def outcome(info, m):
        key, err, ic, n, al = info
        L = al[m]; routed = 0.0 if L >= INF else (n - L) / n
        routed_err = 0.0 if L >= INF else err[L:].sum()
        routed_all = 0.0 if L >= INF else (n - L) * 400.0
        post = err[ic:].sum() if ic is not None else 0.0
        caught = err[max(L, ic):].sum() if (ic is not None and L < INF) else 0.0
        return dict(routed=routed, post=post, caught=caught, routed_err=routed_err, routed_all=routed_all)

    def summarize(choice):
        F = [(info, choice[k]) for k, info in enumerate(runs_info) if info[2] is not None]
        N = [(info, choice[k]) for k, info in enumerate(runs_info) if info[2] is None]
        of = [outcome(i, m) for i, m in F]; on = [outcome(i, m) for i, m in N]
        caught = sum(o["caught"] for o in of) / sum(o["post"] for o in of)
        warned = sum(1 for (i, m) in F if i[4][m] < i[2])
        prec = sum(o["routed_err"] for o in of + on) / max(sum(o["routed_all"] for o in of + on), 1)
        return dict(caught=caught, warned=warned, routed_failed=float(np.mean([o["routed"] for o in of])),
                    routed_nonfailing=float(np.mean([o["routed"] for o in on])), routed_error_share=prec)

    out = {}
    print("\nFIXED BANDS (no design step)")
    for m in BANDS:
        s = summarize([m] * len(runs_info)); out[f"fixed_{m}"] = s
        print(f"  a_tol {alphas0[m-1]:.3f}: post-failure errors intercepted {s['caught']:.3f}; warned {s['warned']}/19; "
              f"routed share failed {s['routed_failed']:.3f}, never-failing {s['routed_nonfailing']:.3f}; "
              f"routed predictions that were errors {s['routed_error_share']:.3f}")
    print("\nDESIGN PROCEDURE (band chosen on the other 35 runs)")
    for q in QS:
        choice = []
        for k in range(len(runs_info)):
            best = BANDS[0]
            for m in BANDS:
                oth = [outcome(runs_info[j], m) for j in range(len(runs_info))
                       if j != k and not same_model(runs_info[j][0], runs_info[k][0]) and runs_info[j][2] is not None]
                if sum(o["caught"] for o in oth) / sum(o["post"] for o in oth) >= q:
                    best = m
            choice.append(best)
        s = summarize(choice); s["bands"] = {str(float(alphas0[m - 1])): choice.count(m) for m in sorted(set(choice))}
        out[f"design_q{q}"] = s
        print(f"  target {q:.2f}: intercepted {s['caught']:.3f}; warned {s['warned']}/19; routed share failed "
              f"{s['routed_failed']:.3f}, never-failing {s['routed_nonfailing']:.3f}; routed predictions that were "
              f"errors {s['routed_error_share']:.3f}; bands chosen {s['bands']}", flush=True)
    pairs = sum(1 for x in runs_info for y in runs_info if same_model(x[0], y[0]))
    print(f"\ncompanion pairs excluded: {pairs // 2} (each trajectory has {pairs / len(runs_info):.0f})")
    print("experiments:", sorted(set(x[0][0] for x in runs_info)))
    json.dump(out, open(os.path.join(HERE, "..", "results", "json", "interceptor_lomo.json"), "w"), indent=1)
    print("\nwrote interceptor_lomo.json")


if __name__ == "__main__":
    main()
