"""Every coverage-based result, recomputed on the PRIMARY-ANALYSIS thresholds.

Record I13: calibrate_population_threshold is a seeded Monte Carlo estimate. The
primary analysis and Table 2 seed it per held-out run (seed = i, via
calibrate_leave_one_out_thresholds); the matched-specificity audit and scripts
built on it used seed = 0 throughout. Coverage and false-alarm rates must come
from ONE threshold realization, so everything here uses the primary one.

Authors' decision (16 Nov 2026), option B: compare at about 0.02. Family at
per-detector 0.010 (Table 2-path FAR 0.0192) against the Shell at per-detector
0.10 (FAR 0.0219); the Shell's published 5 per cent setting is also reported.
Option A (family at the Shell's own rate, per-detector 0.006) is reported in one
line, as the paper will.

GATES (abort on failure):
  * family at per-detector 0.05: 13/19 (Table 3)
  * Shell at per-detector 0.05: the published warned set, leads 0.158 / 0.105 /
    0.263 (the per-run values behind Table 1's cell means)
  * tau sweep Shell column equals tau_sens_006.out (3/17, 3/19, 3/19, 4/25, 6/31)

usage: python3 analysis_primary_B.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
from math import comb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


rg = _load("rg", "analysis_table2_regenerate.py")
fc = _load("fc", "analysis_family_curve.py")
aud = fc.sm.aud
from enhanced_ews_pipeline import (calibrate_leave_one_out_thresholds,
                                   apply_onset_threshold, detect_persistent_failure)

REP = [("Mahalanobis", "mahalanobis_matrix"), ("Energy", "energy_matrix"),
       ("MCDropout", "mc_dropout_var_matrix")]
FAM_GRID = [0.005, 0.006, 0.010, 0.050, 0.100, 0.200, 0.400]
SHELL_GRID = [0.010, 0.020, 0.050, 0.100, 0.150, 0.200, 0.300, 0.400, 0.600, 0.800]
TAUS = [0.60, 0.65, 0.70, 0.75, 0.80]
TAU_SHELL_PUBLISHED = {0.60: (3, 17), 0.65: (3, 19), 0.70: (3, 19), 0.75: (4, 25), 0.80: (6, 31)}
_cache = {}


def gate(ok, msg):
    print(f"  {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
    if not ok:
        raise SystemExit("gate failed: " + msg)


def thresholds(name, runs, fpr):
    k = (name, fpr)
    if k not in _cache:
        _cache[k] = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=fpr)
    return _cache[k]


def onset(alphas, s, t):
    o = apply_onset_threshold(alphas, s, t, persistence=aud.PERSISTENCE)
    return float(o["alpha_ews"]) if o["detection_method"] == "calibrated_threshold_crossing" else None


def onsets(data, fpr):
    """Per run: per-detector rep onsets, family onset, dynamical onset, Shell onset."""
    out = {}
    for name, (runs, alphas, ua, meta) in data.items():
        lo = thresholds(name, runs, fpr)
        for i, r in enumerate(runs):
            rep = {d: onset(alphas, rg.series(r, k), lo[i][d]) for d, k in REP}
            vals = [v for v in rep.values() if v is not None]
            fam = min(vals) if vals else None
            dyn = onset(alphas, rg.series(r, "ac1_detrended"), lo[i]["AC1"])
            shell = max(dyn, fam) if (dyn is not None and fam is not None) else None
            out[(name, meta[i][0], meta[i][1])] = dict(rep=rep, fam=fam, dyn=dyn, shell=shell)
    return out


def failures(data, tau_acc=0.70, tau_auc=0.70):
    out = {}
    for name, (runs, alphas, ua, meta) in data.items():
        tau = tau_auc if ua else tau_acc
        for i, r in enumerate(runs):
            f = detect_persistent_failure(alphas, aud.perf_curve(r, ua), tau, aud.PERSISTENCE)
            if f["sustained"]:
                out[(name, meta[i][0], meta[i][1])] = float(alphas[f["idx"]])
    return out


def warned(on, fail, key):
    return {k: fail[k] - on[k][key] for k in fail if on[k][key] is not None and on[k][key] < fail[k]}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) * 0.5 ** n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = aud.load(args.data)
    fail = failures(data)
    print(f"confirmed failures at tau=0.70: {len(fail)}\n\nGATES")

    on05 = onsets(data, 0.05)
    gate(len(warned(on05, fail, "fam")) == 13, "family at 0.05: 13/19 (Table 3)")
    sh05 = warned(on05, fail, "shell")
    gate(set(sh05) == {tuple(x) for x in aud.SHELL_WARNED}, "Shell at 0.05: published warned set")
    gate(sorted(round(v, 3) for v in sh05.values()) == [0.105, 0.158, 0.263],
         "Shell leads 0.105 / 0.158 / 0.263")

    # ---------------- option B ----------------
    on10f = onsets(data, 0.010); on10s = onsets(data, 0.10)
    fam = warned(on10f, fail, "fam"); sh10 = warned(on10s, fail, "shell")
    S = set(sh05)
    print("\nOPTION B  family per-detector 0.010 vs Shell (published 0.05; matched 0.10)")
    print(f"  family {len(fam)}/19; Shell@0.05 {len(sh05)}/19; Shell@0.10 {len(sh10)}/19; "
          f"same Shell set at 0.05 and 0.10: {set(sh10) == S}")
    both = len(S & set(fam)); b = len(set(fam) - S); c = len(S - set(fam))
    print(f"  Shell set contained in family: {S <= set(fam)}; paired both/Shell-only/family-only/neither "
          f"{both}/{c}/{b}/{19-both-b-c}; exact McNemar p {mcnemar(b, c):.4f}")
    reg = [v for k, v in fam.items() if on10f[k]["fam"] > 0]
    zero = [k for k in fam if on10f[k]["fam"] == 0]
    print(f"  family leads excl. alpha=0 onset: n={len(reg)} median {np.median(reg):.3f} "
          f"mean {np.mean(reg):.3f} range {min(reg):.3f}-{max(reg):.3f}; alpha=0 onsets {zero}")
    incl = list(fam.values())
    print(f"  including alpha=0 run(s): n={len(incl)} median {np.median(incl):.3f} mean {np.mean(incl):.3f}")
    share = [(fail[k] - on10f[k]['fam']) / fail[k] for k in fam if on10f[k]["fam"] > 0]
    print(f"  rate-free share (a*-onset)/a*, excl. alpha=0: median {np.median(share):.3f} "
          f"range {min(share):.3f}-{max(share):.3f} (n={len(share)})")
    print("  shared failures, lead: family | Shell@0.05 | Shell@0.10")
    for k in sorted(S):
        print(f"    {str(k):48} {fam.get(k, float('nan')):.3f} | {sh05[k]:.3f} | {sh10.get(k, float('nan')):.3f}")
    sole = {d: 0 for d, _ in REP}; multi = 0; wo = 0
    for k in fam:
        before = [d for d, v in on10f[k]["rep"].items() if v is not None and v < fail[k]]
        if len(before) == 1: sole[before[0]] += 1
        else: multi += 1
        if any(d != "MCDropout" for d in before): wo += 1
    print(f"  sole detector of the warning: {sole}; more than one: {multi}; "
          f"family without MC-Dropout {wo}/19")

    # ---------------- option A, one line ----------------
    on006 = onsets(data, 0.006); famA = warned(on006, fail, "fam")
    bA = len(set(famA) - S); cA = len(S - set(famA))
    print(f"\nOPTION A (reported in one sentence)  family per-detector 0.006: {len(famA)}/19, "
          f"shared {len(S & set(famA))}, Shell-only {cA}, McNemar p {mcnemar(bA, cA):.4f}")

    # ---------------- anomalous fold ----------------
    runs, alphas, ua, meta = data["FDA-radiography"]
    lo = thresholds("FDA-radiography", runs, 0.010)
    print("\nFDA-radiography energy threshold by fold, per-detector 0.010 (primary):")
    print("  " + "  ".join(f"{m[0]}{m[1]}:{lo[i]['Energy']:+.3f}" for i, m in enumerate(meta)))

    # ---------------- curve coverages ----------------
    print("\nOPERATING CURVE coverage (primary thresholds)")
    for g in FAM_GRID:
        print(f"  family nominal {g:.3f}: {len(warned(onsets(data, g), fail, 'fam'))}/19", flush=True)
    for g in SHELL_GRID:
        print(f"  Shell  nominal {g:.3f}: {len(warned(onsets(data, g), fail, 'shell'))}/19", flush=True)

    # ---------------- tau table ----------------
    print("\nTAU (family per-detector 0.010, Shell 0.05; primary thresholds)")
    for t in TAUS:
        f_ = failures(data, t, t); s_ = len(warned(on05, f_, "shell")); fm = warned(on10f, f_, "fam")
        gate((s_, len(f_)) == TAU_SHELL_PUBLISHED[t], f"tau {t}: Shell {s_}/{len(f_)} matches published")
        print(f"   tau {t:.2f}: confirmed {len(f_)}  Shell {s_}/{len(f_)}={s_/len(f_):.3f}  family "
              f"{len(fm)}/{len(f_)}={len(fm)/len(f_):.3f}  ratio {len(fm)/s_:.2f}  median lead "
              f"{np.median([v for k, v in fm.items() if on10f[k]['fam'] > 0]):.3f}", flush=True)
    print("  decoupled (tau_acc, tau_auc):")
    for ta in (0.65, 0.70, 0.75):
        for tu in (0.65, 0.70, 0.75):
            f_ = failures(data, ta, tu); s_ = len(warned(on05, f_, "shell")); fm = len(warned(on10f, f_, "fam"))
            print(f"   {ta:.2f} {tu:.2f}: confirmed {len(f_)}  Shell {s_}/{len(f_)}={s_/len(f_):.3f}  "
                  f"family {fm}/{len(f_)}={fm/len(f_):.3f}  ratio {fm/s_:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
