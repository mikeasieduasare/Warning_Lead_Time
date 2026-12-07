# Warning Lead Time for Medical Imaging AI Under Controlled Distribution Shift

Code and per-run outputs for the manuscript *"Warning Lead Time for Medical Imaging AI Under Controlled Distribution Shift"* (Results in Engineering, revised submission RINENG-D-26-23095).

**Warning Lead Time** (Δα) is the interval along an ordered shift trajectory between a monitor's alarm and the Critical Failure Point α\*, the first shift level at which model performance falls below a prespecified acceptability threshold (τ = 0.70) and stays below it for two consecutive levels. An alarm counts only if it is raised strictly before α\*. The study reports Warning Lead Time together with false-alarm rate and coverage for every alerting rule.

## Design

Four experiments in a 2 × 2 design: two shift mechanisms (Fourier Domain Adaptation and pixel-space linear blending) crossed with two imaging domains (chest radiography and histopathology). Each uses three architectures (ResNet18, DenseNet121, ViT-B/16) and three seeds, 36 runs in total. A fixed panel of 400 source images is evaluated at each of 20 shift levels, α = 0 to 1, and every monitoring signal is stored per image and per level.

## Repository layout

```
data/runs/        The 36 per-run output files (.npz, about 10 MB). Every result
                  in the paper is computed from these; no GPU is needed.
data/panel/       Labels of the 400-image evaluation panel and its partner (target)
                  images, used by the label-concordance analyses (Section 5.3.3).
src/              Shared modules: onset detection, threshold calibration,
                  failure detection, Safety Shell, surrogates (enhanced_ews_pipeline.py);
                  the FDA shift operator; histopathology data loading.
scripts/          Experiment runners (GPU) that produced data/runs, one per experiment.
analysis/         Every analysis reported in the revised manuscript and supplement.
  run_availability.py   Runs an analysis with alarm-availability onsets (see below).
  original_submission/  Analyses of the original submission, kept for reference.
figures/          Scripts for Figures 1 to 5; output is written to figures/output/.
results/logs/     The console output of every analysis, as used for the manuscript.
results/json/     Machine-readable outputs used by Figure 5 and the routing analyses.
```

## Reproducing the results

```bash
pip install -r requirements.txt
D=data/runs

# Representation family (9/19) and Safety Shell (3/19) at point B (Section 5.5.2, Table 7)
python -I analysis/run_availability.py analysis_primary_B.py --data $D

# Alarms on resampled unshifted streams (Section 5.10, Table S7)
python -I analysis/analysis_null_alpha0.py --data $D

# CUSUM and unlabeled accuracy estimation (Section 5.9)
python -I analysis/analysis_baselines_cusum_atc.py --data $D

# Detection delay against Warning Lead Time (Section 5.11)
python -I analysis/analysis_delay_vs_wlt.py --data $D

# Recalibration on unshifted streams (Section 5.12, Table 8)
python -I analysis/analysis_streamcal_all.py --data $D

# Tolerated band and simulated routing (Section 5.13, Figure 5, Table S9)
python -I analysis/analysis_tolerance_band.py --data $D
python -I analysis/analysis_interceptor.py --data $D
python -I analysis/analysis_interceptor_lomo.py --data $D

# Failures on label-concordant subsets (Section 5.3.3, 12/19)
python -I analysis/analysis_partner_label_integrity.py      # rebuilds the masks in data/panel/
python -I analysis/analysis_concordant_vs_control.py $D
python -I analysis/analysis_concordant_vs_discordant.py $D

# Standardized thresholds (Section 5.8.1, 15/19)
python -I analysis/run_availability.py analysis_calibration_consistent.py --data $D --mode coverage --scheme znorm-LORO --candidates 0.008
```

Each command's output can be compared with the file of the same name in `results/logs/`.

### Alarm availability

The onset rule requires a threshold crossing to persist for two consecutive levels, so an alarm can be raised only at the second of those levels. `run_availability.py` runs any analysis with the onset function replaced by one that reports that level, so that a failure counts as warned only if the alarm is available before α\*. This is the definition used throughout the revised manuscript. Scripts written for the revision that compute alarms directly (for example `analysis_null_alpha0.py`, `analysis_tolerance_band.py`) already use it. Logs produced through the runner are the `*_avail.out` files in `results/logs/`.

## Where each result comes from

| Result | Section | Script |
|---|---|---|
| Representation family 9/19; surrogate alert rate 0.019; unshifted 0.107 | 5.5.2, 5.10; Table 7; Figure 4 | `run_availability.py analysis_primary_B.py`, `analysis_null_alpha0.py` |
| CUSUM 13/19; surrogate 0.021; unshifted 0.499 | 5.9, 5.10; Table 7; Figure 4 | `analysis_baselines_cusum_atc.py`, `analysis_null_alpha0.py` |
| Safety Shell 3/19; surrogate 0.022; unshifted 0.0002 | 5.5.2, 5.10; Table 7; Figure 4 | `run_availability.py analysis_primary_B.py`, `analysis_null_alpha0.py` |
| 20 of 22 warnings before 5% of unshifted streams alarmed | 5.10; Table S7 | `analysis_null_alpha0.py` |
| Standardized thresholds 15/19; surrogate 0.014; unshifted 0.206 | 5.8.1, 5.10; Table 7 | `run_availability.py analysis_calibration_consistent.py` |
| Every rule a shift detector when calibrated on unshifted streams | 5.12; Table 8 | `analysis_streamcal_all.py` |
| Tolerated band bounds Warning Lead Time; coverage 19 to 10 of 19 | 3.3, 5.13; Figure 5; Table S9 | `analysis_tolerance_band.py` |
| Routing: 91% of post-failure misclassifications at a 90% target | 5.13; Figure 5; Table S10 | `analysis_interceptor.py`, `analysis_interceptor_lomo.py` |
| Unlabeled accuracy estimation: 4/10 radiography failures | 5.9; Table 7 | `analysis_baselines_cusum_atc.py` |
| Detection delay credits alarms in runs without an observed threshold crossing | 5.11; Table 7 | `analysis_delay_vs_wlt.py` |
| 12 of 19 failures on label-concordant subsets | 5.3.3 | `analysis_concordant_vs_control.py`, `analysis_concordant_vs_discordant.py` |
| 13 FDA failures at τ = 0.80 | 5.7.1; Table 5 | `analysis_fda_tau080.py` |
| Clinical performance metrics | 5.3.4; Table S1 | `analysis_clinical_metrics.py` |
| Grid resolution and window length | 4.13, 5.6 | `run_availability.py analysis_grid_and_window.py` |
| Causal versions of the dynamical indicator | 5.6 | `run_availability.py analysis_causal_ac1.py` |
| Mahalanobis covariance regularization | 5.8.2 | `run_availability.py analysis_maha_eps_primary.py` |
| Configuration-level bootstrap intervals | 4.13, 5.5.2 | `analysis_cluster_bootstrap.py` |

The Supplementary Material (Table S8) gives the calibration and evaluation data behind each of these.

## Figures

```bash
python figures/make_figure1.py                                          # Figure 1, workflow
python -I figures/example_data.py data/runs results/json/example_runs.json
python figures/make_figure_example.py results/json/example_runs.json    # Figure 2, one run
python figures/make_figure2_consolidated.py --data data/runs            # Figure 3, all trajectories
python figures/make_figure4_operating_curves.py                         # Figure 4, operating curves
python figures/make_figure_band.py                                      # Figure 5, tolerated band
```

Each script writes an EPS file, the version submitted to the journal, alongside PNG and other formats. EPS has no transparency, so `figures/eps_util.py` replaces each partly transparent element with the solid color it shows on white before saving.

Figure 4 plots the operating points recorded in `results/logs/` (`primary_B_avail.out`, `alarm_availability.out` and the `curve_rates_*` logs); the other figures are computed from `data/runs`.

## Run files

Each file in `data/runs/` is named `<prefix>raw_signals_<architecture>_seed<k>.npz`, where the prefix is empty for FDA radiography, `exp2_` for FDA histopathology, `linshift_` for linear-blend radiography and `exp2lin_` for linear-blend histopathology. Each holds `alphas` (20 levels); the per-image matrices (20 levels × 400 images) `correct_matrix`, `entropy_matrix`, `msp_matrix`, `energy_matrix`, `mahalanobis_matrix`, `mc_dropout_var_matrix` and `setsize_matrix`; their per-level means; and the detrended lag-1 autocorrelation `ac1_detrended`. Radiography files also hold `accuracy` (per level) and `val_accuracy`. Histopathology files, whose endpoint is AUROC, also hold `auc_curve` (per level), `val_auc`, `prob_matrix` and `panel_labels`. Load them with `numpy.load(path, allow_pickle=False)`.

## Running the experiments

The runners in `scripts/` were executed on Kaggle Notebooks (GPU) and contain `/kaggle/input/...` dataset paths; point those at local copies of the datasets below to rerun them. They write the files now in `data/runs/`.

| Role | Dataset | Source |
|---|---|---|
| Radiography source | PneumoniaMNIST (MedMNIST v2) | https://medmnist.com/ |
| Radiography target | RSNA Pneumonia Detection Challenge | https://www.kaggle.com/c/rsna-pneumonia-detection-challenge |
| Histopathology source | PatchCamelyon | https://github.com/basveeling/pcam |
| Histopathology target | BreakHis | https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/ |

Each run is seeded (seeds 0, 1, 2). Exact GPU determinism is not guaranteed across hardware; every analysis above runs on the stored outputs and is deterministic.

## Citation

Citation details will be added upon publication.

## License

See `LICENSE`.
