"""Figure 4 (formerly Figure 7; 24 Nov 2026: family per-detector 0.05 point at 0.1133, the Table 2 value; 27 Nov 2026: Safety Shell per-detector 0.05 point (A) at 0.0099, the Table 2 value): operating curves, no selected point.

Coverage counts a failure as warned only if the alarm is RAISED before the
Critical Failure Point (alarm availability; primary_B_avail.out,
baselines_cusum_atc.out). x axis: calibration-pool surrogate alert rate (Table 2
estimator: curve_rates_family.out, curve_rates_shell.out; CUSUM: same joint
resampling of the other runs' nominal regions, baselines_cusum_atc.out).
Points A and B are labeled illustrations, not a selected comparison.

Elsevier: 140 mm (1.5 column), 7 pt lettering, EPS (Type 3 fonts) + TIFF 1000 dpi
RGB without alpha.
usage: python3 make_figure7_curve.py
"""
import os
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
from PIL import Image

MM = 1 / 25.4
FAM_C, SHELL_C, CUSUM_C, INK = "#15181c", "#c8102e", "#2b6cb0", "#15181c"
family = [(0.01074, 9), (0.01917, 9), (0.1133, 13), (0.22583, 14), (0.45160, 16), (0.76356, 18)]
shell = [(0.00127, 2), (0.00326, 2), (0.0099, 3), (0.02187, 3), (0.03315, 3),
         (0.06375, 3), (0.13356, 4), (0.23414, 4), (0.57002, 6), (0.74845, 9)]
cusum = [(0.0065, 11), (0.0208, 13), (0.0332, 14), (0.0635, 15), (0.1449, 15)]
A = ((0.01074, 9), (0.0099, 3))
B = ((0.01917, 9), (0.02187, 3))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial"],
    "font.size": 7, "axes.linewidth": 0.5, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "pdf.fonttype": 42, "ps.fonttype": 3})
fig, ax = plt.subplots(figsize=(140 * MM, 78 * MM))
fig.subplots_adjust(left=0.085, right=0.98, top=0.95, bottom=0.14)
for pts, c, st, mk, lab in ((family, FAM_C, "-", "o", None), (shell, SHELL_C, "--", "s", None),
                             (cusum, CUSUM_C, "-", "^", None)):
    x, y = map(np.array, zip(*pts))
    ax.plot(x, y, st, marker=mk, color=c, linewidth=1.3, markersize=3.4,
            markeredgecolor="white", markeredgewidth=0.5, zorder=5, clip_on=False)
for (f, s), lab in ((A, "A"), (B, "B")):
    ax.plot([f[0], s[0]], [f[1], s[1]], color=INK, linewidth=0.45, linestyle=(0, (1.5, 1.6)), zorder=2)
    ax.text(max(f[0], s[0]) * 1.12, 6.0, lab, fontsize=7, fontweight="bold", color=INK, ha="left", va="center")
ax.annotate("CUSUM on the same\nrepresentation detectors", xy=(0.0058, 12.4), fontsize=7,
            color=CUSUM_C, ha="right", va="center", linespacing=1.3)
ax.annotate("Representation family,\nthreshold crossing", xy=(0.0098, 9.6), fontsize=7,
            color=FAM_C, ha="right", va="center", linespacing=1.3)
ax.annotate("Safety Shell", xy=(0.0014, 2.8), fontsize=7, color=SHELL_C, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_xlim(0.001, 1.0); ax.set_ylim(0, 19); ax.set_yticks([0, 5, 10, 15, 19])
ax.xaxis.set_major_locator(LogLocator(base=10))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=tuple(np.arange(2, 10) * 0.1), numticks=20))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v >= 0.01 else "0.001"))
ax.tick_params(which="major", length=2.6, pad=2.5); ax.tick_params(which="minor", length=1.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("Calibration-pool surrogate alert rate", fontsize=7, labelpad=2.5)
ax.set_ylabel("Failures with an alarm raised before failure (of 19)", fontsize=7, labelpad=2.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "Figure_4")
fig.savefig(f"{out}.eps", format="eps")
for ext, dpi in (("tif", 1000), ("png", 300)):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, facecolor="white"); buf.seek(0)
    im = Image.open(buf).convert("RGBA"); bg = Image.new("RGB", im.size, (255, 255, 255))
    bg.paste(im, mask=im.split()[3])
    (bg.save(f"{out}.tif", compression="tiff_lzw", dpi=(dpi, dpi)) if ext == "tif"
     else bg.save(f"{out}.png", dpi=(dpi, dpi)))
print("wrote", out)
