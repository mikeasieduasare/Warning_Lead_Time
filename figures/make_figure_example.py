"""Worked example of Warning Lead Time on one real run (new Figure 2, 24 Nov 2026).
Linear blending, chest radiography, ViT-B/16, seed 2. All thresholds are this
run's leave-one-run-out thresholds at per-detector 0.10 (the Safety Shell's
setting at point B), from the primary pipeline (analysis_primary_B.onsets).
Alarm = second of the first two consecutive levels above threshold.
usage: python3 make_figure_example.py runs.json  (runs.json from example_data.py)"""
import os, sys, json, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

KEY = "Linear-radiography|ViT_B16|2"
d = json.load(open(sys.argv[1]))[KEY]
a = np.array(d["alphas"]); step = a[1] - a[0]
perf = np.array(d["perf"]); a_star = d["a_star"]
en = np.array(d["series"]["energy_matrix"]); ac = np.array(d["series"]["ac1_detrended"])
thr_e = d["shell"]["thr"]["Energy"]; thr_d = d["shell"]["thr"]["AC1"]
on_e = d["shell"]["onsets"]["Energy"]; on_d = d["shell"]["dyn"]
al_e, al_d = on_e + step, on_d + step; al_s = max(al_e, al_d)
for nm, s, t, on in (("energy", en, thr_e, on_e), ("AC1", ac, thr_d, on_d)):
    i = int(round(on / step)); assert s[i] > t and s[i + 1] > t and not (s[i - 1] > t), nm
assert abs(a_star - 0.579) < 1e-3 and abs(al_e - 0.263) < 1e-3 and abs(al_d - 0.368) < 1e-3
print("a*", round(a_star, 3), "energy alarm", round(al_e, 3), "AC1 alarm", round(al_d, 3),
      "Shell alarm", round(al_s, 3), "WLT energy", round(a_star - al_e, 3), "WLT Shell", round(a_star - al_s, 3))

VIT, INK, REP, DYN, SH = "#C8501E", "#222222", "#1D6FB8", "#6B4E9B", "#B8860B"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
fig, axs = plt.subplots(3, 1, figsize=(6.6, 7.2), sharex=True,
                        gridspec_kw={"height_ratios": [1.25, 1, 1], "hspace": 0.12})
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
    for x, c, ls in ((al_e, REP, ":"), (al_d, DYN, ":"), (a_star, VIT, "-")):
        ax.axvline(x, color=c, ls=ls, lw=1.0, zorder=1)

ax = axs[0]
ax.plot(a, perf, color=VIT, lw=2.0, marker="o", ms=3, zorder=3)
ax.axhline(0.70, color="#444444", ls="--", lw=1.0)
ax.axhspan(0, 0.70, color=VIT, alpha=0.05)
ax.plot([a_star], [0.70], marker="v", ms=7, color=VIT, mec="white", zorder=4)
ax.set_ylim(0.42, 1.0); ax.set_ylabel("Accuracy")
ax.text(a_star + 0.012, 0.93, r"Critical Failure Point $\alpha^*$", color=VIT, fontsize=8.5, va="center")
for y, x0, lab, c in ((0.86, al_e, r"$\Delta\alpha_{energy}=%.3f$" % (a_star - al_e), REP),
                      (0.78, al_s, r"$\Delta\alpha_{shell}=%.3f$" % (a_star - al_s), SH)):
    ax.annotate("", xy=(a_star, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<->", color=c, lw=1.3, shrinkA=0, shrinkB=0))
    ax.text((x0 + a_star) / 2, y + 0.022, lab, color=c, ha="center", fontsize=8.5)
ax.text(0.99, 0.62, r"$\tau = 0.70$", transform=ax.get_yaxis_transform(), ha="right", fontsize=8, color="#444444")

ax = axs[1]
ax.plot(a, en, color=REP, lw=1.8, marker="o", ms=3, zorder=3)
ax.axhline(thr_e, color=REP, ls="--", lw=1.0)
ax.plot([al_e], [en[int(round(al_e / step))]], marker="o", ms=8, mfc="none", mec=REP, mew=1.6, zorder=4)
ax.set_ylabel("Energy score")
ax.text(0.99, thr_e, "threshold", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=REP)
ax.text(al_e - 0.012, en[int(round(al_e / step))] + 0.12, "alarm", ha="right", fontsize=8, color=REP)

ax = axs[2]
ax.plot(a, ac, color=DYN, lw=1.8, marker="o", ms=3, zorder=3)
ax.axhline(thr_d, color=DYN, ls="--", lw=1.0)
ax.plot([al_d], [ac[int(round(al_d / step))]], marker="o", ms=8, mfc="none", mec=DYN, mew=1.6, zorder=4)
ax.set_ylabel("Lag-1 autocorrelation\nof detrended entropy")
ax.set_ylim(-0.6, 1.15)
ax.text(0.99, thr_d, "threshold", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=DYN)
ax.text(al_d + 0.014, ac[int(round(al_d / step))] + 0.04, "alarm; the Safety Shell alarms here", fontsize=8, color=DYN, va="bottom")
ax.set_xlim(0, 1); ax.set_xlabel(r"Shift intensity  $\alpha$")
for ax, l in zip(axs, "abc"):
    ax.text(-0.21, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "Figure_2")
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=1000, facecolor="white", bbox_inches="tight"); buf.seek(0)
Image.open(buf).convert("RGB").save(out + ".tif", compression="tiff_lzw", dpi=(1000, 1000))
from eps_util import save_eps; save_eps(fig, out + ".eps", bbox_inches="tight")  # vector, submitted file
