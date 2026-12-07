"""Table 1 (Safety Shell by architecture, domain and shift) regenerated with the
study's own hierarchical bootstrap (enhanced_ews_pipeline.hierarchical_bootstrap_delta_alpha)
at the primary leave-one-run-out thresholds (per-detector 0.05, seed = held-out
index). Run directly for crossing onsets (gate: Table 1 point estimates 0.158,
0.088, 0.035) or through run_availability.py for alarm-availability onsets.

usage: python3 -I analysis_table1_regen.py --data <npz dir> [--nboot 2000]
"""
import os, sys, argparse, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, p))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rg = _load("rg", "analysis_table2_regenerate.py")
aud = _load("mu", "analysis_matched_uncertainty.py").aud
from enhanced_ews_pipeline import calibrate_leave_one_out_thresholds, hierarchical_bootstrap_delta_alpha

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    ap.add_argument("--nboot", type=int, default=2000); a = ap.parse_args()
    data = aud.load(a.data)
    for name, (runs, alphas, ua, meta) in data.items():
        lo = calibrate_leave_one_out_thresholds(runs, rg.SPECS, nominal_fpr=0.05)
        for arch in ("ResNet18", "DenseNet121", "ViT_B16"):
            idx = [i for i in range(len(runs)) if meta[i][0] == arch]
            res = hierarchical_bootstrap_delta_alpha([runs[i] for i in idx], alpha_max=float(alphas[-1]),
                                                     n_boot=a.nboot, metric_is_auc=ua,
                                                     calibrated_thresholds=[lo[i] for i in idx])
            sc = res["status_counts"]; nf = sc["observed"] + sc["unwarned_failure"]
            lo95, hi95 = res["delta_alpha_ci95"]
            print(f"{name:24s} {arch:12s} failures {nf}  delta {res['delta_alpha_point']:.3f} "
                  f"({lo95:.3f}, {hi95:.3f})  coverage {res['warning_coverage']}  status {sc}", flush=True)
if __name__ == "__main__":
    main()
