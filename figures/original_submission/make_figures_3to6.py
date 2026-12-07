"""Figures 3-6: per-experiment reliability trajectories.

Corrections over the previous version:
  * median across seeds, not mean (a single collapsed run pulled the mean
    across tau in FDA-radiography, implying a crossing at an alpha that
    matches no reported failure)
  * individual seeds shown faintly, so genuine crossings remain visible
  * y-axis reads AUROC, matching the manuscript
  * legend reads ViT-B/16, matching the manuscript
  * threshold labelled as the prespecified acceptability threshold, not a
    clinically validated one
"""
import os
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAU = 0.70
PERSISTENCE = 2
ARCHS = ["ResNet18", "DenseNet121", "ViT_B16"]
LABEL = {"ResNet18": "ResNet18", "DenseNet121": "DenseNet121", "ViT_B16": "ViT-B/16"}
COLOR = {"ResNet18": "#1F77B4", "DenseNet121": "#D62728", "ViT_B16": "#2CA02C"}

# figure number -> (prefix, uses_auroc, ylabel)
FIGS = {
    3: ("raw_signals_",          False, "Accuracy"),
    4: ("exp2_raw_signals_",     True,  "AUROC"),
    5: ("linshift_raw_signals_", False, "Accuracy"),
    6: ("exp2lin_raw_signals_",  True,  "AUROC"),
}


def auroc(y, s):
    y = np.asarray(y).ravel(); s = np.asarray(s).ravel()
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), float); r[order] = np.arange(1, len(s) + 1)
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq)); np.add.at(sums, inv, r)
    r = (sums / cnt)[inv]
    return (r[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)


def perf(run, uses_auroc):
    if uses_auroc:
        pm = np.asarray(run["prob_matrix"], float)
        y = np.asarray(run["panel_labels"]).ravel()
        return np.array([auroc(y, pm[i, :]) for i in range(pm.shape[0])])
    return np.asarray(run["correct_matrix"], float).mean(axis=1)


def alpha_star(alphas, p, tau=TAU, k=PERSISTENCE):
    b = p < tau
    for i in range(len(b) - k + 1):
        if b[i:i + k].all():
            return alphas[i]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    for num, (prefix, uses_auroc, ylabel) in FIGS.items():
        files = sorted(f for f in glob.glob(os.path.join(args.data, "*.npz"))
                       if os.path.basename(f).startswith(prefix))
        by_arch = {a: [] for a in ARCHS}
        for f in files:
            arch = next((a for a in ARCHS if a in os.path.basename(f)), None)
            if arch:
                with np.load(f, allow_pickle=True) as z:
                    by_arch[arch].append({k: z[k] for k in z.files})

        fig, ax = plt.subplots(figsize=(10, 6.5))
        ax.grid(True, color="#DDDDDD", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        crossed = 0

        for arch in ARCHS:
            runs = by_arch[arch]
            if not runs:
                continue
            alphas = np.asarray(runs[0]["alphas"], float)
            curves = []
            for run in runs:
                p = perf(run, uses_auroc)
                curves.append(p)
                ax.plot(alphas, p, color=COLOR[arch], alpha=0.25, lw=1.0, zorder=2)
                a = alpha_star(alphas, p)
                if a is not None:
                    crossed += 1
                    ax.plot([a], [TAU], marker="v", ms=7, color=COLOR[arch],
                            mec="white", mew=0.9, zorder=5)
            ax.plot(alphas, np.nanmedian(np.vstack(curves), axis=0),
                    color=COLOR[arch], lw=2.4, zorder=4, label=LABEL[arch])

        ax.axhline(TAU, color="black", ls="--", lw=1.3, zorder=3,
                   label=r"Acceptability threshold  $\tau = 0.70$")
        ax.plot([], [], marker="v", ls="none", color="#555555", ms=7,
                label=r"Critical Failure Point  $\alpha^{*}$")

        ax.set_xlabel(r"Shift intensity  $\alpha$", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", fontsize=11, framealpha=0.95)

        out = os.path.join(args.outdir, f"Figure_{num}")
        fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
        fig.savefig(out + ".pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Figure {num}: {ylabel:8s} {crossed}/9 runs crossed  -> {out}.png")


if __name__ == "__main__":
    main()
