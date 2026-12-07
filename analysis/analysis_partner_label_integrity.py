import os
import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "panel")  # panel label files
rad = np.load(os.path.join(S, "pl_rad.npz"), allow_pickle=True)
his = np.load(os.path.join(S, "pl_histo.npz"), allow_pickle=True)
panel_h = np.load(os.path.join(S, "panel_labels_histopath.npy")).astype(np.int64)

ok = lambda b: "PASS" if b else "**FAIL**"
print("=" * 72)
print("RADIOGRAPHY INTEGRITY")
print("=" * 72)
src, tgt = rad["source_labels"], rad["partner_labels"]
conc, strict, cls, pi = rad["concordant"], rad["concordant_strict"], rad["partner_class"], rad["panel_indices"]

# independent reproduction of the panel RNG -- a real check, not a self-report
pi_mine = np.random.RandomState(42).choice(624, 400, replace=False)
print(f"  panel_indices reproduce RandomState(42).choice(624,400): {ok(np.array_equal(pi, pi_mine))}")
print(f"  panel_indices unique: {ok(len(set(pi.tolist())) == 400)}")
print(f"  source composition 137neg/263pos: "
      f"{ok((src==0).sum()==137 and (src==1).sum()==263)}  "
      f"(got {int((src==0).sum())}/{int((src==1).sum())})")
print(f"  concordant == (src==tgt): {ok(np.array_equal(conc, src==tgt))}  n={int(conc.sum())}")
print(f"  strict is a subset of concordant: {ok(bool((strict & ~conc).sum()==0))}  n={int(strict.sum())}")
amb = np.array([c.startswith("No Lung Opacity") for c in cls])
print(f"  strict == concordant & ~ambiguous: {ok(np.array_equal(strict, conc & ~amb))}")
print(f"  partner_class values: {dict(zip(*np.unique(cls, return_counts=True)))}")
print(f"  every ambiguous partner has label 0: {ok(bool((tgt[amb]!=0).sum()==0))}")
print(f"  partner files unique: {len(set(rad['partner_files'].tolist()))} of 400")
print()
for nm, m in (("lenient", conc), ("strict", strict)):
    s = src[m]
    maj = max((s==0).sum(), (s==1).sum()) / len(s)
    print(f"  {nm:<8} n={len(s):3d}  {int((s==0).sum()):3d}neg/{int((s==1).sum()):3d}pos"
          f"  majority-class rate={maj:.3f}"
          f"  {'<-- EQUALS tau=0.70, unusable' if abs(maj-0.70)<0.012 else ''}")

print()
print("=" * 72)
print("HISTOPATHOLOGY INTEGRITY + JOIN")
print("=" * 72)
tgt_h, files_h = his["partner_labels"], his["partner_files"]
print(f"  partner labels: {int((tgt_h==0).sum())} benign / {int((tgt_h==1).sum())} malignant"
      f" / {int((tgt_h<0).sum())} unresolved   {ok((tgt_h<0).sum()==0)}")
print(f"  partner files unique: {len(set(files_h.tolist()))} of 400"
      f"  (duplicate mirror predicts ~392)")
print(f"  source panel (from npz): {int((panel_h==0).sum())}neg/{int((panel_h==1).sum())}pos"
      f"  {ok((panel_h==0).sum()==228 and (panel_h==1).sum()==172)}")
conc_h = (panel_h == tgt_h) & (tgt_h >= 0)
s = panel_h[conc_h]
print(f"  CONCORDANT: {int(conc_h.sum())} of 400 ({100*conc_h.mean():.1f}%)")
print(f"    composition {int((s==0).sum())}neg/{int((s==1).sum())}pos")
print(f"    -> histopathology scores AUROC, which is invariant to class prevalence,")
print(f"       so chance stays 0.500 here and tau=0.70 remains interpretable.")
# independence sanity
exp = ((panel_h==0).sum()*(tgt_h==0).sum() + (panel_h==1).sum()*(tgt_h==1).sum())/400
print(f"    expected under independence: {exp:.0f}   observed: {int(conc_h.sum())}")
np.save(os.path.join(S, "conc_histo.npy"), conc_h)
np.save(os.path.join(S, "conc_rad_strict.npy"), strict)
np.save(os.path.join(S, "conc_rad_lenient.npy"), conc)
np.save(os.path.join(S, "src_rad.npy"), src)
print("\n  masks saved for the next step")
