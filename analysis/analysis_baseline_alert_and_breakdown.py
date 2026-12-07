"""Three checks raised by the PI's notes (16 Nov 2026), on the primary thresholds (option B).

1. Coverage with alpha = 0 onsets treated as baseline alerts rather than warnings.
2. Where the discordant failures of the matched comparison come from (experiment, architecture, seed).
3. Coverage of the representation family and the Safety Shell per experiment.

Family at per-detector 0.010; Shell at its published 0.05 (same warned set at 0.10, gated in primary_B).
usage: python3 -I analysis_baseline_alert_and_breakdown.py --data <npz dir>
"""
import os, sys, argparse, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
s = importlib.util.spec_from_file_location("pb", os.path.join(HERE, "analysis_primary_B.py"))
pb = importlib.util.module_from_spec(s); s.loader.exec_module(pb)

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
data = pb.aud.load(a.data)
fail = pb.failures(data); on10 = pb.onsets(data, 0.010); on05 = pb.onsets(data, 0.05)
fam = pb.warned(on10, fail, "fam"); sh = pb.warned(on05, fail, "shell")
print(f"GATE family {len(fam)}/19 (expect 11), Shell {len(sh)}/19 (expect 3)")
assert len(fam) == 11 and len(sh) == 3

F, S = set(fam), set(sh)
zero = {k for k in F if on10[k]["fam"] == 0}
print("\n1. alpha = 0 onsets in the family's warned set:", sorted(zero))
for k in zero:
    print(f"   Shell onset on that run: {on05[k]['shell']}, dynamical onset {on05[k]['dyn']}, in Shell set: {k in S}")
F2 = F - zero
b, c = len(F2 - S), len(S - F2)
print(f"   treating them as baseline alerts: family {len(F2)}/19, Shell {len(S)}/19; both {len(F2 & S)}, "
      f"family-only {b}, Shell-only {c}; exact McNemar p {pb.mcnemar(b, c):.4f}")
print(f"   as published (counted as warnings): family-only {len(F - S)}, Shell-only {len(S - F)}, p {pb.mcnemar(len(F-S), len(S-F)):.4f}")

print("\n2. discordant failures (family warned, Shell did not):")
for k in sorted(F - S):
    print("  ", k, "alpha=0 onset" if k in zero else "")
from collections import Counter
print("   by experiment:", dict(Counter(k[0] for k in F - S)))
print("   by architecture:", dict(Counter(k[1] for k in F - S)))
print("   distinct trained models (arch, seed) per experiment:", {e: len({(k[1], k[2]) for k in F - S if k[0] == e}) for e in {k[0] for k in F - S}})

print("\n3. per experiment: confirmed, family warned, Shell warned")
for e in data:
    ce = [k for k in fail if k[0] == e]
    print(f"   {e:22} {len(ce):2}  family {len([k for k in ce if k in F]):2}  Shell {len([k for k in ce if k in S])}")
