"""
Consolidated reliability-trajectory figure (replaces Figures 2-5).

2 x 2 panel: rows are shift mechanism, columns are imaging domain.
Each panel shows per-seed trajectories (faint) and the per-architecture
median (bold), the acceptability threshold tau, and the Critical Failure
Point for each architecture that sustained a crossing.

Run from the directory holding the 36 .npz files, or pass --data DIR.
"""
import os
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TAU = 0.70
PERSISTENCE = 2
ARCHS = ["ResNet18", "DenseNet121", "ViT_B16"]
ARCH_LABEL = {"ResNet18": "ResNet18", "DenseNet121": "DenseNet121", "ViT_B16": "ViT-B/16"}
COLORS = {"ResNet18": "#1D6FB8", "DenseNet121": "#1D9E75", "ViT_B16": "#C8501E"}

# (row, col, prefix, uses_auroc, panel_title)
PANELS = [
    (0, 0, "raw_signals_",          False, "FDA shift, radiography"),
    (0, 1, "exp2_raw_signals_",     True,  "FDA shift, histopathology"),
    (1, 0, "linshift_raw_signals_", False, "Linear blending, radiography"),
    (1, 1, "exp2lin_raw_signals_",  True,  "Linear blending, histopathology"),
]


def auroc(y_true, scores):
    """Rank-based AUROC; returns nan if only one class present."""
    y = np.asarray(y_true).ravel()
    s = np.asarray(scores).ravel()
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return (ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)


def performance_curve(run, uses_auroc):
    if uses_auroc:
        pm = np.asarray(run["prob_matrix"], float)
        y = np.asarray(run["panel_labels"]).ravel()
        return np.array([auroc(y, pm[i, :]) for i in range(pm.shape[0])])
    return np.asarray(run["correct_matrix"], float).mean(axis=1)


def save_tif(fig, out, dpi=1000):
    """Elsevier halftone/combination artwork: TIFF, RGB without alpha, LZW."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", bbox_inches="tight")
    buf.seek(0)
    Image.open(buf).convert("RGB").save(f"{out}.tif", compression="tiff_lzw", dpi=(dpi, dpi))


def critical_failure_point(alphas, perf, tau=TAU, persistence=PERSISTENCE):
    """First alpha below tau that stays below for `persistence` levels."""
    below = perf < tau
    for i in range(len(below) - persistence + 1):
        if below[i:i + persistence].all():
            return alphas[i]
    return None


def draw_cfps(ax, cfps, ms=6, fs=7.5):
    """One triangle per (architecture, failure point), stacked above tau by
    architecture so coincident failure points of different architectures stay
    visible; a number beside a triangle gives how many seeds share that point."""
    for (arch, a), n in sorted(cfps.items()):
        k = ARCHS.index(arch)
        yk = TAU + 0.035 + 0.045 * k
        ax.plot([a, a], [TAU, yk], color=COLORS[arch], lw=0.6, zorder=5)
        ax.plot([a], [yk], marker="v", ms=ms, color=COLORS[arch],
                mec="white", mew=0.8, zorder=6, ls="none")
        if n > 1:
            ax.text(a + 0.012, yk, str(n), fontsize=fs, color=COLORS[arch],
                    ha="left", va="center", fontweight="bold", zorder=6)


def load_panel(data_dir, prefix):
    files = sorted(f for f in glob.glob(os.path.join(data_dir, "*.npz"))
                   if os.path.basename(f).startswith(prefix))
    by_arch = {a: [] for a in ARCHS}
    for f in files:
        arch = next((a for a in ARCHS if a in os.path.basename(f)), None)
        if arch is None:
            continue
        with np.load(f, allow_pickle=True) as z:
            by_arch[arch].append({k: z[k] for k in z.files})
    return by_arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", help="directory containing the 36 .npz files")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "Figure_3"))
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    n_crossed = {}
    for row, col, prefix, uses_auroc, title in PANELS:
        ax = axes[row, col]
        by_arch = load_panel(args.data, prefix)
        crossed = total = 0
        cfps = {}

        for arch in ARCHS:
            runs = by_arch.get(arch, [])
            if not runs:
                continue
            alphas = np.asarray(runs[0]["alphas"], float)
            curves = []
            for run in runs:
                perf = performance_curve(run, uses_auroc)
                curves.append(perf)
                ax.plot(alphas, perf, color=COLORS[arch], alpha=0.30, lw=1.0, zorder=2)
                total += 1
                a_star = critical_failure_point(alphas, perf)
                if a_star is not None:
                    crossed += 1
                    cfps.setdefault((arch, round(float(a_star), 3)), 0)
                    cfps[(arch, round(float(a_star), 3))] += 1
            # Median, not mean: with three seeds a single collapsed run drags the
            # mean below tau even when the other runs never cross, which would
            # contradict the per-run crossing counts reported in the panel.
            med = np.nanmedian(np.vstack(curves), axis=0)
            ax.plot(alphas, med, color=COLORS[arch], lw=2.4, zorder=4,
                    solid_capstyle="round")

        draw_cfps(ax, cfps)
        ax.axhline(TAU, color="#444444", ls="--", lw=1.1, zorder=3)
        ax.axhspan(0.0, TAU, color="#C8501E", alpha=0.05, zorder=1)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylim(0.35, 1.02)
        ax.set_xlim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.97, 0.06, f"{crossed}/{total} crossed", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5, color="#333333")
        n_crossed[title] = (crossed, total)

    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Accuracy")
    axes[0, 1].set_ylabel("AUROC")
    axes[1, 1].set_ylabel("AUROC")
    for c in (0, 1):
        axes[1, c].set_xlabel(r"Shift intensity  $\alpha$")

    handles = [Line2D([], [], color=COLORS[a], lw=2.2, label=ARCH_LABEL[a]) for a in ARCHS]
    handles += [
        Line2D([], [], color="#444444", ls="--", lw=1.1, label=r"Acceptability threshold $\tau=0.70$"),
        Line2D([], [], color="#444444", marker="v", ls="none", ms=6,
               label=r"Critical Failure Point $\alpha^*$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.015), fontsize=9.5)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    fig.savefig(f"{args.out}.pdf", bbox_inches="tight")
    save_tif(fig, args.out)
    fig.savefig(f"{args.out}.png", dpi=300, bbox_inches="tight")
    from eps_util import save_eps; save_eps(fig, f"{args.out}.eps", bbox_inches="tight")  # vector, submitted file
    print("wrote", args.out + ".pdf", "and", args.out + ".png")
    for k, (c, t) in n_crossed.items():
        print(f"  {k}: {c}/{t} crossed")


if __name__ == "__main__":
    main()
