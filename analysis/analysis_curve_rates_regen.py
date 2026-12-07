"""Recompute the operating curves' false-alarm rates on the Table 2 code path.

WHY. The curve figure's x-axis came from analysis_table2_loro_far.rates, which
uses seed=0 for every held-out run, so all nine runs of an experiment draw the
same random index sequence and the nine estimates share one realization. That
inflates variance: in a seed sweep its Shell estimate swung over a 3.7x range,
and at per-detector nominal 0.05 it gives 0.0148 where the Table 2 path gives
0.00946 +/- 0.00044 (four seed offsets, each varying the per-run seed).

Table 2 uses analysis_table2_regenerate.py, which seeds per run (seed=i). Unless
the curve is recomputed on that path, the figure and Table 2 report different
false-alarm rates for the SAME rule at the SAME nominal setting, which a reviewer
checking one against the other would find immediately.

Only the RATES are recomputed. Coverage and lead times involve no surrogates at
all -- they come from onset timings against alpha* -- so the published curve
coverages (family_curve.out, shell_system_matched.out, shell_extended.out) stand
unchanged and are reproduced here from those files for assembly.

Each point is the mean over `--offsets` seed offsets, with the spread reported,
so the figure can show rates that are stated to the precision they support.

usage: python3 analysis_curve_rates_regen.py --data <dir> --rule shell|family
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def _load(nm, path):
    s = importlib.util.spec_from_file_location(nm, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


mu = _load("mu", "analysis_matched_uncertainty.py")
aud = mu.aud

# Nominal grids as used for the published curves.
GRID = {
    "shell": ([0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80],
              "SafetyShell"),
    "family": ([0.005, 0.006, 0.01, 0.05, 0.10, 0.20, 0.40],
               "SingleFamilyRepresentation"),
}

# Published coverage at each nominal point, from the curve outputs. Surrogate
# count does not enter these, so they carry over unchanged.
COVERAGE = {
    "shell": {0.01: "3/19", 0.02: "3/19", 0.05: "3/19", 0.10: "3/19",
              0.15: "3/19", 0.20: "3/19", 0.30: "4/19", 0.40: "5/19",
              0.60: "6/19", 0.80: "10/19"},
    "family": {0.005: "11/19", 0.006: "11/19", 0.01: "11/19", 0.05: "14/19",
               0.10: "15/19", 0.20: "17/19", 0.40: "17/19"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rule", required=True, choices=["shell", "family"])
    ap.add_argument("--surrogates", type=int, default=400)
    ap.add_argument("--offsets", type=int, default=3)
    args = ap.parse_args()
    data = aud.load(args.data)
    grid, key = GRID[args.rule]
    offs = [i * 100 for i in range(args.offsets)]

    print(f"{args.rule} operating curve, false-alarm rates recomputed on the")
    print(f"Table 2 code path (analysis_table2_regenerate.py, per-run seeds),")
    print(f"{args.surrogates} surrogates, {len(offs)} seed offsets.\n")
    print(f"  {'nominal':>9}{'FAR':>11}{'sd':>10}{'range':>21}{'coverage':>11}")

    for c in grid:
        means = []
        for o in offs:
            per = [mu.experiment_rates(runs, alphas, c, args.surrogates, o)[key]
                   for _, (runs, alphas, _, _) in data.items()]
            means.append(float(np.mean(per)))
        m = np.array(means)
        rng = f"{m.min():.5f}-{m.max():.5f}"
        print(f"  {c:>9.3f}{m.mean():>11.5f}{m.std(ddof=1):>10.5f}{rng:>21}"
              f"{COVERAGE[args.rule].get(c, '?'):>11}", flush=True)

    print("\nCoverage is carried over from the published curve outputs: it is")
    print("computed from onset timings against the Critical Failure Point and")
    print("involves no surrogates, so the estimator change does not touch it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
