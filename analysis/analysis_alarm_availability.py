"""PI audit (19 Nov 2026): crossing onset versus alarm availability, and warnings
available after the standardization baseline.

The onset rule reports the FIRST grid level of a crossing that persists for
`persistence` (=2) levels, so the alarm is only AVAILABLE one level later. This
script recounts warning coverage and lead under three definitions:

  crossing  : onset level < Critical Failure Point level   (the paper's current rule)
  available : onset level + (persistence-1) < CFP level   (alarm issued before the failure level)
  available_le : onset level + (persistence-1) <= CFP level (alarm no later than the failure level)

and, for the per-run standardized scheme (znorm-LORO), whether the alarm becomes
available only after the run's own standardization baseline (first BASELINE_FRAC
of levels) has been observed.

It also reports the dynamical indicator's dependence on future observations:
ac1_detrended is computed on residuals from a full-series (two-sided) Gaussian
trend, so the AC1 value at level k depends on levels after k.

GATES: family at per-detector 0.010 covers 11/19 (crossing); Shell at 0.10 covers
3/19; znorm-LORO at 0.008 covers 18/19.

usage: python3 -I analysis_alarm_availability.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


pb = _load("pb", "analysis_primary_B.py")
cc = _load("cc", "analysis_calibration_consistent.py")
far = cc.far
from enhanced_ews_pipeline import apply_onset_threshold

PERS = pb.aud.PERSISTENCE


def gate(ok, msg):
    print(("GATE OK   " if ok else "GATE FAIL ") + msg, flush=True)
    if not ok:
        sys.exit(1)


def idx(alphas, a):
    return int(np.argmin(np.abs(np.asarray(alphas) - a)))


def count(onsets, fail, key, alphas_of):
    res = {"crossing": [], "available": [], "available_le": []}
    for k, a_star in fail.items():
        o = onsets[k][key]
        if o is None:
            continue
        al = alphas_of[k]
        io, ic = idx(al, o), idx(al, a_star)
        ia = io + (PERS - 1)
        if io < ic:
            res["crossing"].append((k, a_star - o))
        if ia < ic:
            res["available"].append((k, a_star - al[ia]))
        if ia <= ic:
            res["available_le"].append((k, a_star - al[min(ia, len(al) - 1)]))
    return res


def summary(tag, res):
    for d, v in res.items():
        leads = [x for _, x in v]
        med = f"median lead {np.median(leads):.3f}" if leads else ""
        print(f"  {tag:34s} {d:13s} {len(v):2d}/19  {med}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = pb.aud.load(args.data)
    fail = pb.failures(data)
    gate(len(fail) == 19, f"19 confirmed failures (got {len(fail)})")
    alphas_of = {}
    for name, (runs, alphas, ua, meta) in data.items():
        for i in range(len(runs)):
            alphas_of[(name, meta[i][0], meta[i][1])] = np.asarray(alphas, float)

    on10f = pb.onsets(data, 0.010); on10s = pb.onsets(data, 0.10); on05 = pb.onsets(data, 0.05)
    fam = count(on10f, fail, "fam", alphas_of); sh = count(on10s, fail, "shell", alphas_of)
    sh05 = count(on05, fail, "shell", alphas_of); fam05 = count(on05, fail, "fam", alphas_of)
    gate(len(fam["crossing"]) == 11, f"family 0.010 crossing 11/19 (got {len(fam['crossing'])})")
    gate(len(sh["crossing"]) == 3, f"Shell 0.10 crossing 3/19 (got {len(sh['crossing'])})")

    print("\nPOOLED LORO (primary thresholds)")
    summary("family, per-detector 0.010 (FAR .019)", fam)
    summary("Shell, per-detector 0.10 (FAR .022)", sh)
    summary("Shell, per-detector 0.05 (FAR .010)", sh05)
    summary("family, per-detector 0.05 (FAR .113)", fam05)
    fa = {k for k, _ in fam["available"]}; sa = {k for k, _ in sh["available"]}
    b = len(fa - sa); c = len(sa - fa)
    print(f"  paired, alarm available before failure level: family only {b}, Shell only {c}, "
          f"both {len(fa & sa)}; exact McNemar p = {pb.mcnemar(b, c):.4f}")
    zero = [k for k, x in fam["crossing"] if abs(on10f[k]['fam']) < 1e-9]
    print(f"  family onsets at alpha = 0: {len(zero)} {zero}")

    # standardized scheme
    print("\nZNORM-LORO (each run standardized on its own first "
          f"{far.BASELINE_FRAC:.0%} of levels), per-detector 0.008 (FAR .014)")
    zon = {}
    for name, (runs, alphas, ua, meta) in data.items():
        for i, r in enumerate(runs):
            th = cc.thresholds(runs, i, 0.008, True)
            vals = []
            for d, key, _ in cc.REP:
                o = apply_onset_threshold(alphas, cc.sig(r, key, True), th[d], persistence=PERS)
                if o["detection_method"] == "calibrated_threshold_crossing":
                    vals.append(float(o["alpha_ews"]))
            zon[(name, meta[i][0], meta[i][1])] = {"fam": min(vals) if vals else None}
    z = count(zon, fail, "fam", alphas_of)
    gate(len(z["crossing"]) == 18, f"znorm crossing 18/19 (got {len(z['crossing'])})")
    summary("znorm family", z)
    nb = {k: max(2, int(len(alphas_of[k]) * far.BASELINE_FRAC)) for k in fail}
    after = [(k, x) for k, x in z["available"]
             if idx(alphas_of[k], zon[k]["fam"]) + (PERS - 1) >= nb[k]]
    print(f"  baseline = first {nb[next(iter(nb))]} levels (alpha <= "
          f"{alphas_of[next(iter(nb))][nb[next(iter(nb))] - 1]:.3f})")
    print(f"  alarm available before failure AND after baseline acquired: {len(after)}/19"
          + (f"  median lead {np.median([x for _, x in after]):.3f}" if after else ""))
    fail_before_base = [k for k in fail if idx(alphas_of[k], fail[k]) < nb[k]]
    print(f"  failures whose CFP lies inside the baseline window: {len(fail_before_base)}")
    pooled_after = [(k, x) for k, x in fam["available"]
                    if idx(alphas_of[k], on10f[k]['fam']) + (PERS - 1) >= nb[k]]
    print(f"  (pooled family, for comparison: alarm available before failure and after level "
          f"{nb[next(iter(nb))]}: {len(pooled_after)}/19)")

    # failure levels
    cfp = sorted(fail.values())
    print(f"\nCFP range {min(cfp):.3f} to {max(cfp):.3f}; baseline window ends alpha "
          f"{alphas_of[next(iter(nb))][nb[next(iter(nb))] - 1]:.3f}")


if __name__ == "__main__":
    main()
