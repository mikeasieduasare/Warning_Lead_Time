"""Strengthening item 6 (19 Nov 2026): area under the warning-coverage curve.

A single summary of each operating curve in Figure 7 that does not depend on a
chosen point. Coverage at rate r is the largest coverage the monitor reaches at
any measured operating point with calibration-pool surrogate alert rate <= r
(a step function; 0 below the lowest measured point, which is conservative for
any curve whose lowest point lies above the left end of the range). The area is
the mean of that coverage over r log-uniform on the range, divided by 19, so it
reads as the average share of failures warned. Prespecified range: 0.01 to 0.10,
the alert rates a monitoring deployment would plausibly tolerate; 0.005 to 0.20 is
reported as a sensitivity check.

Curve points are those plotted in Figure 7 (primary_B_avail.out,
curve_rates_family.out, curve_rates_shell.out, baselines_cusum_atc.out).

usage: python3 -I analysis_warning_curve_area.py
"""
import numpy as np

CURVES = {
    "Representation family": [(0.01074, 9), (0.01917, 9), (0.10868, 13), (0.22583, 14),
                              (0.45160, 16), (0.76356, 18)],
    "Safety Shell": [(0.00127, 2), (0.00326, 2), (0.00935, 3), (0.02187, 3), (0.03315, 3),
                     (0.06375, 3), (0.13356, 4), (0.23414, 4), (0.57002, 6), (0.74845, 9)],
    "CUSUM family": [(0.0065, 11), (0.0208, 13), (0.0332, 14), (0.0635, 15), (0.1449, 15)],
}


def area(pts, lo, hi, n=20001):
    r = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    cov = np.array([y[x <= v].max() if (x <= v).any() else 0 for v in r])
    return cov.mean() / 19


for lo, hi in ((0.01, 0.10), (0.005, 0.20)):
    print(f"range {lo} to {hi} (log-uniform), mean share of 19 failures warned:")
    res = {k: area(v, lo, hi) for k, v in CURVES.items()}
    for k, v in res.items():
        print(f"  {k:24s} {v:.3f}  ({v * 19:.1f} of 19)")
    print(f"  ratio family / Shell {res['Representation family'] / res['Safety Shell']:.2f}; "
          f"CUSUM / Shell {res['CUSUM family'] / res['Safety Shell']:.2f}\n")
print("Note: the family's lowest measured point (0.0107) lies just above 0.01; below it the family is"
      " scored 0, so the 0.01 to 0.10 area slightly understates the family.")
