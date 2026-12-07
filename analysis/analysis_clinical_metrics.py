"""Sensitivity, specificity and false-negative rate under shift (R4#5).

R4#5: "Clinically relevant sensitivity, specificity, and false-negative behavior
should also be considered." Aggregate accuracy and AUROC do not say whether a
failing model is missing disease or over-calling it. This reports both, at
baseline and at each confirmed failure's Critical Failure Point, on the full panel
and on the label-concordant panel (Section 4.6.3), so the label-validity effect
under linear blending is visible rather than hidden.

INPUTS. Run files (correct_matrix per image and shift level). Labels: histopathology
run files carry panel_labels; radiography labels come from
partner_labels_radiography.npz (source_labels), recovered on Kaggle by
recover_partner_labels.py. Partner labels for both domains come from the two
partner_labels_*.npz files. Label files are treated as untrusted input: loaded
with allow_pickle=False.

Predicted class is recovered from correctness: binary task, so a correct image
was predicted as its label and an incorrect one as the other class. Positive =
disease (pneumonia; malignant).

GATES (abort on failure):
  * radiography source labels 137/263; strict concordant 95 (47/48); concordant 160
  * histopathology concordant 177 (65/112)
  * alignment: the label file's panel_indices must be IDENTICAL to the pipeline's
    own build_fixed_panel_indices draw (PneumoniaMNIST test set, n = 624). The run
    pipeline builds Subset(test_ds, panel_indices) in that order, so column j of
    every correct_matrix is panel image j and source_labels[j] is its label.

  A first version used a statistical alignment gate (concordant minus discordant
  correctness at alpha = 1 under linear blending). It was INVALID and is removed:
  a PneumoniaMNIST model on a pure RSNA image tends to give a near-constant
  answer, so the gap is set by label composition (about -0.60 if it calls
  everything positive, +0.60 if negative) whatever the alignment. It failed on
  that basis, not on misalignment. The identity gate replaces it.

usage: python3 -I analysis_clinical_metrics.py --data <npz dir> --labels <dir>
"""
import os
import sys
import glob
import argparse
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

_s = importlib.util.spec_from_file_location(
    "gw", os.path.join(HERE, "analysis_grid_and_window.py"))
gw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gw)
aud = gw.aud
from enhanced_ews_pipeline import detect_persistent_failure  # noqa: E402


def gate(ok, msg):
    print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        raise SystemExit(f"gate failed: {msg}")


def rates(correct, y):
    pred = np.where(correct, y, 1 - y)
    P, N = (y == 1), (y == 0)
    sens = (pred[P] == 1).mean()
    spec = (pred[N] == 0).mean()
    return sens, spec, 1 - sens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()

    rad = np.load(os.path.join(args.labels, "rad.npz"), allow_pickle=False)
    his = np.load(os.path.join(args.labels, "histo.npz"), allow_pickle=False)
    y_rad = rad["source_labels"].astype(int)
    conc_rad = rad["concordant"].astype(bool)
    strict_rad = rad["concordant_strict"].astype(bool)

    sample = sorted(glob.glob(os.path.join(args.data, "exp2_raw_signals_*")))[0]
    y_his = np.load(sample, allow_pickle=False)["panel_labels"].astype(int)
    conc_his = (his["partner_labels"].astype(int) == y_his)

    print("GATES")
    gate(tuple(np.bincount(y_rad)) == (137, 263), "radiography labels 137/263")
    gate(int(conc_rad.sum()) == 160, "radiography concordant 160")
    gate(int(strict_rad.sum()) == 95
         and tuple(np.bincount(y_rad[strict_rad])) == (47, 48),
         "radiography strict concordant 95 (47/48)")
    gate(int(conc_his.sum()) == 177
         and tuple(np.bincount(y_his[conc_his])) == (65, 112),
         "histopathology concordant 177 (65/112)")

    labels = {"radiography": (y_rad, strict_rad), "histopathology": (y_his, conc_his)}

    from enhanced_ews_pipeline import build_fixed_panel_indices
    ref = build_fixed_panel_indices(range(624), 400, seed=42)
    gate(np.array_equal(rad["panel_indices"], ref),
         "radiography label order identical to the pipeline's panel draw")

    print("\nRESULTS  (positive = disease; sensitivity / specificity / FNR)")
    print("Baseline = first shift level. At failure = each confirmed failure's alpha*.")
    for name, pre, ia in gw.EXPERIMENTS:
        dom = "radiography" if "radiography" in name else "histopathology"
        y, conc = labels[dom]
        raw = gw.load_by_arch(args.data, pre)
        base = {"full": [], "conc": []}
        fail = {"full": [], "conc": []}
        nf = 0
        for a in gw.ARCHS:
            for r in raw[a]:
                al = np.asarray(r["alphas"], float)
                C = np.asarray(r["correct_matrix"], bool)
                base["full"].append(rates(C[0], y))
                base["conc"].append(rates(C[0][conc], y[conc]))
                f = detect_persistent_failure(al, aud.perf_curve(r, ia),
                                              gw.TAU, aud.PERSISTENCE)
                if f["sustained"]:
                    nf += 1
                    i = f["idx"]
                    fail["full"].append(rates(C[i], y))
                    fail["conc"].append(rates(C[i][conc], y[conc]))
        print(f"\n{name}  ({nf} confirmed failures)")
        for lab, d in (("baseline", base), ("at failure", fail)):
            for p in ("full", "conc"):
                if not d[p]:
                    print(f"  {lab:<11}{p:<5}  none")
                    continue
                m = np.array(d[p])
                print(f"  {lab:<11}{p:<5}  sens {m[:,0].mean():.3f} "
                      f"[{m[:,0].min():.3f}-{m[:,0].max():.3f}]  "
                      f"spec {m[:,1].mean():.3f} "
                      f"[{m[:,1].min():.3f}-{m[:,1].max():.3f}]  "
                      f"FNR {m[:,2].mean():.3f}", flush=True)
    print("\nconc = label-concordant panel (radiography strict, n=95; "
          "histopathology n=177).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
