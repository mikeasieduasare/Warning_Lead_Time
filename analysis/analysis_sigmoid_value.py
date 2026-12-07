"""Does the Boltzmann sigmoid (Section 4.11) earn a place? Two prespecified tests.

R3#8 asks why a four-parameter Boltzmann sigmoid and whether alternatives were
considered. No reported result uses the fit, so it is kept only if it does
something relevant. Two uses are tested, both decided before running:

  1. MODEL COMPARISON. Boltzmann 4PL against linear (2), quadratic (3),
     three-parameter logistic with the lower asymptote fixed at chance (3), and a
     four-parameter Weibull decay (4), fitted to every one of the 36 trajectories,
     compared by AICc (n = 20 points). Answers "were alternatives considered".
  2. GRID INDEPENDENCE (R1#9, R4#6). For each of the 19 confirmed failures, the
     fitted Boltzmann curve's crossing of tau, alpha_fit, is a failure location
     not tied to the 20-level grid. If the grid only quantizes the boundary,
     alpha_fit lies in (alpha* - one step, alpha*]. Count how many do.

Fits use the current run files, not the seed-level CSVs (which predate the
reported analysis; record I12). Earlier test, steepness vs warned: null, p = 0.72.

usage: python3 analysis_sigmoid_value.py --data <npz dir>
"""
import os, sys, argparse, importlib.util, warnings
import numpy as np
from scipy.optimize import curve_fit, brentq
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
_s = importlib.util.spec_from_file_location("gw", os.path.join(HERE, "analysis_grid_and_window.py"))
gw = importlib.util.module_from_spec(_s); _s.loader.exec_module(gw)
aud = gw.aud
from enhanced_ews_pipeline import detect_persistent_failure


def boltz(a, lo, hi, c, s): return lo + (hi - lo) / (1 + np.exp((a - c) / s))
def weib(a, lo, hi, lam, k): return lo + (hi - lo) * np.exp(-(np.clip(a, 0, None) / lam) ** k)


def fit_all(a, y, chance):
    out = {}
    hi0, lo0 = y[:3].mean(), y[-3:].mean()
    try:
        p, _ = curve_fit(boltz, a, y, p0=[lo0, hi0, 0.5, 0.08],
                         bounds=([0, 0, -0.5, 1e-3], [1, 1, 1.5, 2]), maxfev=20000)
        out["Boltzmann 4PL"] = (boltz(a, *p), 4, p)
    except Exception:
        pass
    try:
        f3 = lambda a, hi, c, s: boltz(a, chance, hi, c, s)
        p, _ = curve_fit(f3, a, y, p0=[hi0, 0.5, 0.08],
                         bounds=([0, -0.5, 1e-3], [1, 1.5, 2]), maxfev=20000)
        out["logistic 3P (floor=chance)"] = (f3(a, *p), 3, p)
    except Exception:
        pass
    try:
        p, _ = curve_fit(weib, a, y, p0=[lo0, hi0, 0.5, 3],
                         bounds=([0, 0, 1e-3, 0.3], [1, 1, 3, 30]), maxfev=20000)
        out["Weibull 4P"] = (weib(a, *p), 4, p)
    except Exception:
        pass
    for deg, nm in ((1, "linear 2P"), (2, "quadratic 3P")):
        c = np.polyfit(a, y, deg); out[nm] = (np.polyval(c, a), deg + 1, c)
    return out


def aicc(y, yhat, k):
    n = len(y); rss = max(float(np.sum((y - yhat) ** 2)), 1e-12)
    return n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    args = ap.parse_args()
    best, within2, cross = {}, {}, []
    n_runs = 0
    for name, pre, ia in gw.EXPERIMENTS:
        raw = gw.load_by_arch(args.data, pre)
        chance = 0.5 if ia else 263 / 400 if "radiography" in name else 0.5
        for arch in gw.ARCHS:
            for k, r in enumerate(raw[arch]):
                a = np.asarray(r["alphas"], float); y = np.asarray(aud.perf_curve(r, ia), float)
                fits = fit_all(a, y, chance)
                sc = {m: aicc(y, f[0], f[1]) for m, f in fits.items()}
                b = min(sc, key=sc.get); best[b] = best.get(b, 0) + 1; n_runs += 1
                for m in sc:
                    if sc[m] - sc[b] <= 2: within2[m] = within2.get(m, 0) + 1
                f = detect_persistent_failure(a, y, gw.TAU, aud.PERSISTENCE)
                if f["sustained"] and "Boltzmann 4PL" in fits:
                    p = fits["Boltzmann 4PL"][2]; astar = a[f["idx"]]; step = a[1] - a[0]
                    g = lambda x: boltz(x, *p) - gw.TAU
                    try:
                        af = brentq(g, a[0], a[-1]) if g(a[0]) * g(a[-1]) < 0 else None
                    except Exception:
                        af = None
                    cross.append((name, arch, k, astar, af, step))
    print(f"TEST 1  model comparison by AICc over {n_runs} trajectories")
    for m in ["Boltzmann 4PL", "logistic 3P (floor=chance)", "Weibull 4P", "quadratic 3P", "linear 2P"]:
        print(f"  {m:<28} best in {best.get(m,0):>2}   within 2 AICc of best in {within2.get(m,0):>2}")
    inside = sum(1 for *_, astar, af, st in cross if af is not None and astar - st < af <= astar + 1e-9)
    near = sum(1 for *_, astar, af, st in cross if af is not None and abs(af - astar) <= st)
    print(f"\nTEST 2  grid independence, {len(cross)} confirmed failures")
    print(f"  fitted crossing in (alpha* - step, alpha*]: {inside}/{len(cross)}")
    print(f"  fitted crossing within one step of alpha*: {near}/{len(cross)}")
    for nm, ar, k, astar, af, st in cross:
        flag = "" if af is not None and abs(af - astar) <= st else "   <-- outside one step"
        print(f"    {nm:22}{ar:12}s{k}  alpha*={astar:.3f}  fitted={'none' if af is None else f'{af:.3f}'}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
