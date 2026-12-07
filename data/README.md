# Data

`runs/` holds the 36 per-run output files (one per experiment, architecture and seed) from which every result in the manuscript is computed. The top-level README describes their contents and naming.

`panel/` holds labels for the fixed 400-image evaluation panel, used by the label-concordance analyses: `pl_rad.npz` (radiography source and partner labels, partner class and file names), `pl_histo.npz` (histopathology partner labels and file names) and `panel_labels_histopath.npy`. The `conc_*.npy` and `src_rad.npy` masks are derived from these by `analysis/analysis_partner_label_integrity.py`.

The raw imaging datasets are not included; see the Datasets table in the top-level README for where to download them.
