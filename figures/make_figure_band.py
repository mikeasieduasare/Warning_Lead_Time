"""Tolerated band (new Figure 5, 24 Nov 2026). Data: tolerance_band.json (std_val:
representation detectors standardized on the run's own unshifted panel, per-detector
target 0.01; the rows of former Table 9) and interceptor.json (fixed bands, same rule).
usage: python3 figures/make_figure_band.py"""
import os, json, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(HERE, "..", "results", "json")
T = json.load(open(os.path.join(J, "tolerance_band.json")))["std_val"]
I = json.load(open(os.path.join(J, "interceptor.json")))
a = np.array([r["a_tol"] for r in T])
cov = np.array([r["coverage"] for r in T]); nf = np.array([r["nonfailing"] for r in T])
alarm = np.array([r["median_alarm"] for r in T]); wlt = np.array([r["median_wlt"] for r in T])
rate = np.array([r["unshifted_rate"] for r in T])
fx = [I[f"fixed_{m}"] for m in range(1, 9)]
caught = np.array([f["caught"] for f in fx]); rf = np.array([f["routed_failed"] for f in fx])
rn = np.array([f["routed_nonfailing"] for f in fx])
# gates against the manuscript (former Table 9 and Section 5.13)
assert list(cov) == [19, 19, 19, 19, 18, 16, 14, 10] and set(nf) == {17}
assert abs(alarm[0] - 0.211) < 1e-3 and abs(alarm[-1] - 0.526) < 1e-3
assert abs(wlt[0] - 0.368) < 1e-3 and abs(wlt[-1] - 0.105) < 1e-3
assert abs(caught[6] - 0.910) < 1e-3 and abs(caught[5] - 0.979) < 1e-3

C1, C2, C3, INK = "#1D6FB8", "#C8501E", "#1D9E75", "#222222"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True)
for ax in axs.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0.368, color="#999999", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(-0.01, 0.38)
kw = dict(lw=2.0, marker="o", ms=4)

ax = axs[0, 0]
ax.plot(a, cov, color=C1, label="Failures warned (of 19)", **kw)
ax.plot(a, nf, color=C2, ls="--", label="Runs without an observed crossing, alarmed (of 17)", **kw)
ax.set_ylim(0, 20.5); ax.set_yticks([0, 5, 10, 15, 17, 19]); ax.set_ylabel("Runs"); ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.text(0.366, 7.0, "primary\nband", ha="right", fontsize=7.5, color="#777777")

ax = axs[0, 1]
ax.plot(a, alarm, color=C1, label="Median alarm level", **kw)
ax.plot(a, wlt, color=C3, label="Median Warning Lead Time", **kw)
ax.plot([0, 0.368], [0, 0.368], color="#777777", lw=0.9, ls="--", label=r"Band edge $\alpha_{tol}$")
ax.set_ylim(0, 0.6); ax.set_ylabel(r"Shift intensity $\alpha$")
ax.legend(frameon=False, fontsize=8, loc="upper left")

ax = axs[1, 0]
ax.plot(a, rate, color=C2, **kw)
ax.set_yscale("log"); ax.set_ylim(5e-5, 0.1)
ax.set_ylabel("Alarm rate on unshifted streams")
ax.set_xlabel(r"Tolerated band $\alpha_{tol}$")

ax = axs[1, 1]
ax.plot(a, caught, color=C1, label="Post-failure misclassifications routed", **kw)
ax.plot(a, rf, color=C2, label="Predictions routed, failed runs", **kw)
ax.plot(a, rn, color=C2, ls="--", label="Predictions routed, runs without a crossing", **kw)
# held-out estimates (band chosen on the other 35 trajectories); at 90% and 95% every
# trajectory received the same band, so the estimate sits at that width
for q, x, tx in (("0.9", 0.316, 0.215), ("0.95", 0.263, 0.075)):
    dq = I[f"design_q{q}"]
    b = dq["bands"]
    assert len(b) == 1 and abs(float(next(iter(b))) - x) < 1e-3, b          # one band for all 36
    assert abs(dq["caught"] - caught[int(round(x / a[1]))]) < 1e-9          # equals the fixed-band value
    ax.plot([x], [dq["caught"]], marker="*", ms=12, color=INK, mec="white", mew=0.6, zorder=6, ls="none")
    ax.annotate(f"held-out, {int(float(q)*100)}% target", xy=(x, dq["caught"]), xytext=(tx, 1.05),
                fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
ax.set_ylim(0.3, 1.12); ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_ylabel("Share")
ax.set_xlabel(r"Tolerated band $\alpha_{tol}$")
ax.plot([], [], marker="*", ms=10, color=INK, ls="none", label="Held-out band selection")
ax.legend(frameon=False, fontsize=8, loc="lower left")
for ax, l in zip(axs.flat, "abcd"):
    ax.text(-0.2, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")
fig.tight_layout()
out = os.path.join(HERE, "output", "Figure_5")
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=1000, facecolor="white", bbox_inches="tight"); buf.seek(0)
Image.open(buf).convert("RGB").save(out + ".tif", compression="tiff_lzw", dpi=(1000, 1000))
from eps_util import save_eps; save_eps(fig, out + ".eps", bbox_inches="tight")  # vector, submitted file
print("ok", list(zip(np.round(a, 3), np.round(caught, 3), np.round(rf, 3), np.round(rn, 3))))
