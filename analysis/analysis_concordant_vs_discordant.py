"""
Isolate the label-validity effect: draw balanced subsets of IDENTICAL size
and composition from the concordant pool and from the DISCORDANT pool.
The two differ in exactly one respect -- whether the retained source label
can still be correct at high alpha -- so the gap between their alpha*
distributions is the label effect, with composition held fixed.
"""
import sys, os, glob
import numpy as np
from scipy.stats import rankdata

D = sys.argv[1]
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "panel")  # panel label files
TAU, NDRAW = 0.70, 400

rad = np.load(os.path.join(S, "pl_rad.npz"), allow_pickle=True)
his = np.load(os.path.join(S, "pl_histo.npz"), allow_pickle=True)
panel_his = np.load(os.path.join(S, "panel_labels_histopath.npy")).astype(np.int64)

src_r, tgt_r = rad["source_labels"], rad["partner_labels"]
amb_r = np.array([c.startswith("No Lung Opacity") for c in rad["partner_class"]])
# strict concordance excluded ambiguous partners; exclude them from the
# discordant pool too, so the only difference between pools is label agreement
conc_r = (src_r == tgt_r) & ~amb_r
disc_r = (src_r != tgt_r) & ~amb_r

conc_h = (panel_his == his["partner_labels"])
disc_h = ~conc_h


def auc_rows(y, P):
    r = rankdata(P, axis=1)
    pos = y == 1
    n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(P.shape[0], np.nan)
    return (r[:, pos].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def cfp(alphas, R, tau=TAU):
    sub = np.asarray(R) < tau
    for i in range(len(sub) - 1):
        if sub[i] and sub[i + 1]:
            return float(alphas[i])
    return None


def dist(d, alphas, labels, pool, k, curve, rng):
    neg = np.flatnonzero(pool & (labels == 0))
    pos = np.flatnonzero(pool & (labels == 1))
    vals, cens = [], 0
    for _ in range(NDRAW):
        ix = np.concatenate([rng.choice(neg, k, replace=False),
                             rng.choice(pos, k, replace=False)])
        a = cfp(alphas, curve(d, ix))
        if a is None: cens += 1
        else: vals.append(a)
    if not vals:
        return f"never crossed (c100%)", None
    return (f"{np.median(vals):.3f}[{np.percentile(vals,5):.3f},"
            f"{np.percentile(vals,95):.3f}] c{100*cens/NDRAW:.0f}%"), np.median(vals)


for title, prefix, kind in (("Linear-radiography", "linshift_raw_signals", "rad"),
                            ("Linear-histopathology", "exp2lin_raw_signals", "his"),
                            ("FDA-radiography", "raw_signals", "rad")):
    if kind == "rad":
        labels, cpool, dpool = src_r, conc_r, disc_r
        curve = lambda d, ix: d["correct_matrix"][:, ix].mean(axis=1)
        metric = "accuracy"
    else:
        labels, cpool, dpool = panel_his, conc_h, disc_h
        curve = lambda d, ix: auc_rows(panel_his[ix], d["prob_matrix"][:, ix])
        metric = "AUROC"

    counts = {f"{p}-{c}": int((pool & (labels == c)).sum())
              for p, pool in (("conc", cpool), ("disc", dpool)) for c in (0, 1)}
    k = min(counts.values())
    print("=" * 100)
    print(f"{title}  metric={metric}   pool sizes {counts}")
    print(f"  largest balanced subset drawable from BOTH pools: {k} per class (n={2*k})")
    print("=" * 100)
    print(f"{'run':<20}{'concordant a*':>30}{'discordant a*':>30}{'shift':>12}")
    for f in sorted(x for x in glob.glob(os.path.join(D, prefix + "_*.npz"))
                    if os.path.basename(x).startswith(prefix + "_")):
        d = np.load(f, allow_pickle=True)
        al = d["alphas"]
        sc, mc = dist(d, al, labels, cpool, k, curve, np.random.RandomState(7))
        sd, md = dist(d, al, labels, dpool, k, curve, np.random.RandomState(7))
        gap = (f"{mc-md:+.3f}" if (mc is not None and md is not None)
               else ("conc only" if md is None else "disc only"))
        print(f"{os.path.basename(f)[len(prefix)+1:-4]:<20}{sc:>30}{sd:>30}{gap:>12}")
    print()
print("'shift' = median concordant alpha* minus median discordant alpha*.")
print("Positive => failure arrives LATER when the label is guaranteed valid,")
print("i.e. part of the measured failure was label corruption rather than")
print("loss of model capability.")
