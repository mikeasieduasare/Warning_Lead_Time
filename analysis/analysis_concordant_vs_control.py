"""
Does model failure persist on pairs where the retained source label CANNOT
be wrong?   (reviewers R1#3, R3#3, R4#1)

Fixes two defects in my first attempt:
  (1) the "bootstrap" wrote resampled indices into a BOOLEAN mask, which
      silently collapses duplicates -- that is a ~63% subsample, not a
      bootstrap. Now carried as integer index arrays, duplicates intact.
  (2) AUROC is computed by vectorised rank statistics rather than 40,000
      sklearn calls per run, and validated against sklearn first.
"""
import sys, os, glob
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = sys.argv[1]
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "panel")  # panel label files
TAU, NDRAW, NBOOT = 0.70, 500, 2000
W = sys.stdout

conc_rad = np.flatnonzero(np.load(os.path.join(S, "conc_rad_strict.npy")))
src_rad = np.load(os.path.join(S, "src_rad.npy"))
conc_his = np.flatnonzero(np.load(os.path.join(S, "conc_histo.npy")))
panel_his = np.load(os.path.join(S, "panel_labels_histopath.npy")).astype(np.int64)


def auc_rows(y, P):
    """AUROC per row of P (A,n) against binary y (n,), via Mann-Whitney
    with average ranks for ties -- identical to sklearn's definition."""
    r = rankdata(P, axis=1)
    pos = y == 1
    n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(P.shape[0], np.nan)
    return (r[:, pos].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


# --- validate the fast AUROC before trusting it ----------------------
_d = np.load(os.path.join(D, "exp2lin_raw_signals_ResNet18_seed0.npz"), allow_pickle=True)
_ref = np.array([roc_auc_score(panel_his, _d["prob_matrix"][i]) for i in range(20)])
_fast = auc_rows(panel_his, _d["prob_matrix"])
assert np.allclose(_ref, _fast, atol=1e-12), "fast AUROC disagrees with sklearn"
print(f"fast AUROC validated against sklearn: max diff "
      f"{np.abs(_ref-_fast).max():.2e}\n", file=W, flush=True)


def cfp(alphas, R, tau=TAU):
    sub = np.asarray(R) < tau
    for i in range(len(sub) - 1):
        if sub[i] and sub[i + 1]:
            return float(alphas[i])
    return None


def matched_idx(rng, labels, idx):
    """Random indices with the SAME per-class counts as `idx`, drawn without
    replacement from the full panel irrespective of concordance."""
    out = []
    for c in np.unique(labels):
        k = int((labels[idx] == c).sum())
        out.append(rng.choice(np.flatnonzero(labels == c), k, replace=False))
    return np.concatenate(out)


def summarise(vals, cens, n):
    if not len(vals):
        return f"never crossed ({cens}/{n})"
    return (f"{np.median(vals):.3f}[{np.percentile(vals,5):.3f},"
            f"{np.percentile(vals,95):.3f}] c{100*cens/n:.0f}%")


EXPTS = [
    ("Linear-radiography",    "linshift_raw_signals", "rad"),
    ("Linear-histopathology", "exp2lin_raw_signals",  "his"),
    ("FDA-radiography",       "raw_signals",          "rad"),
    ("FDA-histopathology",    "exp2_raw_signals",     "his"),
]

for title, prefix, kind in EXPTS:
    idx0 = conc_rad if kind == "rad" else conc_his
    labels = src_rad if kind == "rad" else panel_his
    metric = "accuracy" if kind == "rad" else "AUROC"

    def curve(d, ix, kind=kind):
        if kind == "rad":
            return d["correct_matrix"][:, ix].mean(axis=1)
        return auc_rows(panel_his[ix], d["prob_matrix"][:, ix])

    print("=" * 104, file=W)
    print(f"{title}   metric={metric}   concordant n={len(idx0)} "
          f"({int((labels[idx0]==0).sum())}neg/{int((labels[idx0]==1).sum())}pos)", file=W)
    print("=" * 104, file=W)
    print(f"{'run':<20}{'a* full':>9}{'a* conc':>9}{'conc bootstrap 90% (c=censored)':>34}"
          f"{'matched control, 500 draws':>32}", file=W, flush=True)

    files = sorted(f for f in glob.glob(os.path.join(D, prefix + "_*.npz"))
                   if os.path.basename(f).startswith(prefix + "_"))
    for f in files:
        d = np.load(f, allow_pickle=True)
        alphas = d["alphas"]
        a_full = cfp(alphas, d["accuracy" if kind == "rad" else "auc_curve"])
        a_conc = cfp(alphas, curve(d, idx0))

        rng = np.random.RandomState(1)
        bv, bc = [], 0
        for _ in range(NBOOT):
            a = cfp(alphas, curve(d, rng.choice(idx0, len(idx0), replace=True)))
            if a is None: bc += 1
            else: bv.append(a)

        rng2 = np.random.RandomState(2)
        cv, cc = [], 0
        for _ in range(NDRAW):
            a = cfp(alphas, curve(d, matched_idx(rng2, labels, idx0)))
            if a is None: cc += 1
            else: cv.append(a)

        run = os.path.basename(f)[len(prefix) + 1:-4]
        fs = f"{a_full:.3f}" if a_full is not None else "cens"
        cs = f"{a_conc:.3f}" if a_conc is not None else "cens"
        print(f"{run:<20}{fs:>9}{cs:>9}{summarise(bv,bc,NBOOT):>34}"
              f"{summarise(cv,cc,NDRAW):>32}", file=W, flush=True)
    print(file=W, flush=True)
