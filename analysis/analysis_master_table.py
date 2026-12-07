"""Review response (19 Nov 2026): one table comparing every monitor on every criterion
(new Table 7, Section 5.11).

Rules: representation family at point B (per-detector 0.010), Safety Shell at
per-detector 0.10 (point B), CUSUM family (0.005), standardized calibration (0.008),
ATC (alarm when the estimate is below 0.70 at two consecutive levels).

Columns, all under alarm availability:
  coverage and median Warning Lead Time over the 19 confirmed failures;
  calibration-pool surrogate alert rate (from the logs named below, not recomputed);
  unshifted alarm rate and warnings with p0 <= 0.05 (null of analysis_null_alpha0,
    same seeds; for ATC the threshold t is the run's own, set on its labeled
    alpha = 0 panel, and the null resamples that panel's confidences);
  median detection delay over runs with an alarm, and runs that never failed with
    an alarm (of 17);
  share of post-failure errors in runs warned before alpha* (as Section 5.11).

GATES: coverage 9 / 3 / 13 / 15 / 6; unshifted rates of the four rules of
null_alpha0.out to 3 decimals; p0 counts 8 / 3 / 12 / 14.

usage: python3 -I analysis_master_table.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


nl = _load("nl", "analysis_null_alpha0.py")
pb, rg, cu, REP, INF = nl.pb, nl.rg, nl.cu, nl.REP, nl.INF
from enhanced_ews_pipeline import windowed_ews_indicators

RULES = ["family 0.010", "Shell 0.100", "CUSUM 0.005", "standardized 0.008", "ATC"]
POOL_RATE = {"family 0.010": (0.019, "primary_B_avail.out"), "Shell 0.100": (0.022, "primary_B_avail.out"),
             "CUSUM 0.005": (0.021, "baselines_cusum_atc.out"),
             "standardized 0.008": (0.014, "calib_consistent_far008.out"),
             "ATC": (0.008, "baselines_cusum_atc.out")}
NS = 400; TAU = 0.70


def atc_first(est):
    """est (m, n): alarm index (second of two consecutive levels below 0.70)."""
    b = est < TAU; pair = b[:, :-1] & b[:, 1:]
    return np.where(pair.any(axis=1), pair.argmax(axis=1) + 1, INF)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    data = pb.aud.load(a.data)
    fail = pb.failures(data)
    S = {m: dict(lead=[], p0=[], rate=[], delay=[], nf=0, post=[0, 0]) for m in RULES}
    for name, (runs, alphas, ua, meta) in data.items():
        n = len(alphas)
        lo = {f: pb.thresholds(name, runs, f) for f in (0.006, 0.010, 0.050, 0.10)}
        for i, r in enumerate(runs):
            key = (name, meta[i][0], meta[i][1])
            real = nl.monitors(i, runs, n, {d: rg.series(r, k)[None, :] for d, k in REP},
                               rg.series(r, "ac1_detrended")[None, :], lo)
            msp = np.asarray(r["msp_matrix"], float); c = np.asarray(r["correct_matrix"], float)
            t = np.quantile(msp[0], 1 - c[0].mean())
            real["ATC"] = atc_first((msp > t).mean(axis=1)[None, :])
            mm = np.asarray(r["entropy_matrix"]).shape[1]
            rng = np.random.RandomState(5000 + i); idx = rng.randint(mm, size=(NS, n, mm))
            Sn = {d: np.asarray(r[k], float)[0][idx].mean(axis=2) for d, k in REP}
            ent = np.asarray(r["entropy_matrix"], float)[0][idx].mean(axis=2)
            ac1 = np.array([windowed_ews_indicators(e)["ac1"] for e in ent])
            null = nl.monitors(i, runs, n, Sn, ac1, lo)
            null["ATC"] = atc_first((msp[0][idx] > t).mean(axis=2))
            err = (1 - c).sum(axis=1)
            ic = int(np.argmin(np.abs(alphas - fail[key]))) if key in fail else None
            for m in RULES:
                L = int(real[m][0]); s = S[m]
                s["rate"].append(float((null[m] < INF).mean()))
                if L < INF:
                    s["delay"].append(float(alphas[L]))
                    if ic is None:
                        s["nf"] += 1
                if ic is not None:
                    s["post"][1] += err[ic:].sum()
                    if L < ic:
                        s["lead"].append(fail[key] - float(alphas[L]))
                        s["p0"].append(float((null[m] <= L).mean()))
                        s["post"][0] += err[ic:].sum()
        print(f"  done {name}", flush=True)
    cov = [len(S[m]["lead"]) for m in RULES]
    ok = cov == [9, 3, 13, 15, 6]
    rates = [round(float(np.mean(S[m]["rate"])), 3) for m in RULES[:4]]
    ok2 = rates == [0.107, 0.000, 0.499, 0.206]
    p0 = [sum(v <= 0.05 for v in S[m]["p0"]) for m in RULES[:4]]
    ok3 = p0 == [8, 3, 12, 14]
    print(f"GATES coverage {cov} {'PASS' if ok else 'FAIL'}; unshifted {rates} {'PASS' if ok2 else 'FAIL'}; "
          f"p0 {p0} {'PASS' if ok3 else 'FAIL'}")
    if not (ok and ok2 and ok3):
        raise SystemExit("CHECK FAILED")
    print("\nTABLE 7")
    print("rule | coverage | median WLT | pool rate | unshifted rate | p0<=0.05 | median delay | never-failing runs alarmed | post-failure errors after warning")
    for m in RULES:
        s = S[m]
        print(f"{m} | {len(s['lead'])}/19 | {np.median(s['lead']):.3f} | {POOL_RATE[m][0]:.3f} ({POOL_RATE[m][1]}) | "
              f"{np.mean(s['rate']):.4f} | {sum(v <= 0.05 for v in s['p0'])}/{len(s['p0'])} | "
              f"{np.median(s['delay']) if s['delay'] else float('nan'):.3f} (n={len(s['delay'])}) | {s['nf']}/17 | "
              f"{s['post'][0] / s['post'][1]:.3f}")


if __name__ == "__main__":
    main()
