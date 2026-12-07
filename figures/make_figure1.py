"""Figure 1: workflow of the proposed framework."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

NAVY, NAVY_TXT = "#1D3557", "#FFFFFF"
LIGHT, LIGHT_EDGE, LIGHT_TXT = "#E8F1F6", "#2E6D8E", "#123A52"
AMBER, AMBER_EDGE, AMBER_TXT = "#FDF6E3", "#B8860B", "#6B4E00"
TEAL, TEAL_EDGE, TEAL_TXT = "#E9F5EF", "#1D9E75", "#0C4F39"
ARROW = "#4A4A4A"

TITLE_FS, BODY_FS = 12.0, 10.0
PAD_TOP, PAD_BOT = 3.4, 3.4          # inside-box padding, data units
GAP_TITLE_BODY, LINE_H = 3.9, 3.5

fig, ax = plt.subplots(figsize=(10.5, 14.4))
ax.set_xlim(0, 100); ax.set_ylim(-80, 152); ax.axis("off")


TITLE_H = 4.2

def box_height(n_lines, n_title=1):
    return (PAD_TOP + n_title * TITLE_H + GAP_TITLE_BODY
            + n_lines * LINE_H + PAD_BOT)


def draw(x, y_top, w, title, lines, fill, edge, txt, title_txt=None, lw=1.6,
         force_h=None):
    """x,y_top = top-left corner. title may be str or list of lines."""
    tlines = [title] if isinstance(title, str) else list(title)
    h = force_h if force_h else box_height(len(lines), len(tlines))
    ax.add_patch(FancyBboxPatch(
        (x, y_top - h), w, h,
        boxstyle="round,pad=0,rounding_size=1.4",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))
    cx = x + w / 2
    yt = y_top - PAD_TOP - TITLE_H / 2
    for j, tl in enumerate(tlines):
        ax.text(cx, yt - j * TITLE_H, tl, ha="center", va="center",
                fontsize=TITLE_FS, fontweight="bold",
                color=title_txt or txt, zorder=3)
    yb = yt - (len(tlines) - 1) * TITLE_H - GAP_TITLE_BODY
    for i, ln in enumerate(lines):
        ax.text(cx, yb - i * LINE_H, ln, ha="center", va="center",
                fontsize=BODY_FS, color=txt, zorder=3)
    return y_top - h, cx


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=15, color=ARROW, lw=1.5,
                                 shrinkA=0, shrinkB=0, zorder=1))


def split(x_from, y_from, targets, drop=3.2):
    """Vertical stub, horizontal bus, then arrows down into each target."""
    ybus = y_from - drop
    ax.plot([x_from, x_from], [y_from, ybus], color=ARROW, lw=1.5, zorder=1)
    ax.plot([min(targets), max(targets)], [ybus, ybus], color=ARROW, lw=1.5, zorder=1)
    for tx in targets:
        arrow(tx, ybus, tx, ybus - drop)
    return ybus - drop


def merge(sources, y_from, x_to, drop=3.2):
    ybus = y_from - drop
    for sx in sources:
        ax.plot([sx, sx], [y_from, ybus], color=ARROW, lw=1.5, zorder=1)
    ax.plot([min(sources), max(sources)], [ybus, ybus], color=ARROW, lw=1.5, zorder=1)
    arrow(x_to, ybus, x_to, ybus - drop)
    return ybus - drop


FULL_X, FULL_W = 14, 72
L_X, R_X, HALF_W = 8, 53, 39
y = 148

# Stage 1
y, c1 = draw(FULL_X, y, FULL_W, "1.  Controlled Distribution Shift",
             ["Source images transformed by Fourier Domain Adaptation",
              r"or pixel-space linear blending across $\alpha \in [0,\,1]$"],
             NAVY, NAVY, NAVY_TXT)
arrow(c1, y, c1, y - 5); y -= 5

# Stage 2
y, c2 = draw(FULL_X, y, FULL_W, "2.  Model Inference",
             ["Predictions from three independently fine-tuned",
              "architectures: ResNet18, DenseNet121, ViT-B/16"],
             NAVY, NAVY, NAVY_TXT)

# Stage 3
y = split(c2, y, [L_X + HALF_W / 2, R_X + HALF_W / 2])
h3 = box_height(3, 2)
yl, cl = draw(L_X, y, HALF_W, ["3a.  Dynamical", "Family"],
              ["Lag-1 autocorrelation, variance,", "and skewness of detrended",
               "prediction entropy"],
              LIGHT, LIGHT_EDGE, LIGHT_TXT, force_h=h3)
yr, cr = draw(R_X, y, HALF_W, ["3b.  Representation and", "Uncertainty-Based Family"],
              ["Mahalanobis distance, energy", "score, Monte Carlo dropout",
               "variance"],
              LIGHT, LIGHT_EDGE, LIGHT_TXT, force_h=h3)
y = min(yl, yr)

# Stage 4
y = merge([cl, cr], y, (FULL_X + FULL_W / 2))
y, c4 = draw(FULL_X, y, FULL_W, "4.  Alerting Rules",
             ["Thresholds calibrated leave-one-run-out on early shift levels;",
              "representation family alone, CUSUM on its detectors, and the",
              "Safety Shell, which alarms only when both families cross"],
             AMBER, AMBER_EDGE, AMBER_TXT, title_txt=AMBER_TXT)

# Stage 5
y = split(c4, y, [L_X + HALF_W / 2, R_X + HALF_W / 2])
h5 = box_height(2, 1)
yl, cl = draw(L_X, y, HALF_W, "5a.  Alarm Level of Each Rule",
              ["Second of the first two consecutive",
               r"levels above threshold ($\alpha_{shell}$, $\alpha_{d}$)"],
              NAVY, NAVY, NAVY_TXT, force_h=h5)
yr, cr = draw(R_X, y, HALF_W, r"5b.  Critical Failure Point  $\alpha^{*}$",
              ["First sustained crossing of the", r"acceptability threshold  $\tau$"],
              NAVY, NAVY, NAVY_TXT, force_h=h5)
y = min(yl, yr)

# Stage 6
y = merge([cl, cr], y, (FULL_X + FULL_W / 2))
y, c6 = draw(FULL_X, y, FULL_W, "6.  Warning Lead Time, False-Alarm Rate, Coverage",
             [r"$\Delta\alpha = \alpha^{*} - $ alarm level, credited only if the alarm precedes $\alpha^{*}$",
              "Computed for every alerting rule and every detector"],
             NAVY, NAVY, NAVY_TXT)
arrow(c6, y, c6, y - 5); y -= 5

# Stage 7
y, c7 = draw(FULL_X, y, FULL_W, "7.  Operating-Range Audit",
             ["Each fusion rule compared with its components across",
              "their full operating ranges, not at one setting"],
             TEAL, TEAL_EDGE, TEAL_TXT, title_txt=TEAL_TXT)

handles = [
    FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0", facecolor=NAVY,
                   edgecolor=NAVY, label="Core pipeline stage"),
    FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0", facecolor=LIGHT,
                   edgecolor=LIGHT_EDGE, label="Indicator family (Stage 3)"),
    FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0", facecolor=AMBER,
                   edgecolor=AMBER_EDGE, label="Alerting rules (Stage 4)"),
    FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0", facecolor=TEAL,
                   edgecolor=TEAL_EDGE, label="Audit of fusion rules (Stage 7)"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.095),
          ncol=2, frameon=False, fontsize=10, handlelength=1.7,
          handleheight=1.0, columnspacing=2.4, labelspacing=0.9)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "Figure_1")
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".eps", format="eps", bbox_inches="tight")
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
print("written; bottom of last box at y =", round(y, 1))
