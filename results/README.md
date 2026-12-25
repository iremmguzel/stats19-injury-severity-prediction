# Recorded results

The files in this folder are the recorded aggregate results of the original study runs, converted to English. Values
are copied from the original records without change; only file names, keys, program values (for example feature-group
and level names) and explanatory texts are in English, and the figures are redrawn from these aggregates with the
plotting code of this repository. Nothing here comes from a new run: no model was trained or evaluated to produce this
folder.

New runs never write here. The scripts and run plans write under `runs/` (default paths in
`scripts/model_comparison/_paths.py` and `configs/run_plans/`), so a reproduction can be compared with these files
without overwriting them.

## Periods and roles

- **Development**: training 2021-2023, validation 2024 (`concordant_ibrs` cohort). The 2024 validation year was used to
  select the models, thresholds and calibration parameters, so its values are not independent performance evidence.
  2025 was seen in a pilot study and is reported as a descriptive period.
- **Final test**: January-June 2026 (`concordant_ibrs`), held out until the models were fixed and evaluated once per
  model. No selection was made on it.
- **Main model**: the selected histogram gradient boosting model `E1_hgb_lr005_l31` (missing-data strategy S0, natural
  class balance). E2 (missing data), E3 (class balancing) and E4 (HARD vs SOFT labels) are sensitivity experiments
  around it; E4 uses strategy S2 (`E2_hgb_S2` as the HARD arm).

Intervals are 95% percentile intervals of the paired collision-cluster bootstrap, as recorded. In the permutation
results the spread is the standard deviation of the repeats, not a confidence interval; rank correlations and top-10
overlaps are descriptive; no result is causal.

## Contents

| Folder | Period | Contents |
|---|---|---|
| `model_comparison/` | development | all 17 E1 runs (four each for HGB, RF, DT and LR, one Dummy), candidate selection within each family, selection across families, validation AP with intervals, RF train-validation gap |
| `missing_data_and_balancing/` | development | E2 (S0, S1, S2) and E3 (undersampling, class weights) against the main model; missingness and KSI share by feature |
| `label_sensitivity/development_2024_2025/` | development | E4 HARD-SOFT differences per cell and pair (main pair and Met-excluded pair; secondary populations descriptive), arm metrics, calibration parameters |
| `label_sensitivity/final_test_2026/` | final test | E4 on 2026, main pair and Met-excluded pair |
| `final_test_2026/` | final test | every recorded model on 2026: metrics, AP intervals, paired AP differences against the main model, 2024 vs 2026 figure |
| `explainability/permutation/` | development | grouped permutation importance of the four models (2024 validation sample) |
| `explainability/permutation_hgb_s0_s2/` | development | the same for the main model under S0 and S2 |
| `explainability/label_sensitivity_pair/` | development | the same for the E4 HARD and SOFT arms (AP loss and Brier increase) |

## Scientific caveats carried in the files

- E4: the SOFT arm uses the DfT severity adjustment probabilities. Their model has seen 2024 and 2025 (indirect leakage
  risk in the development periods). For 2026 the original analysis was conditional until DfT confirmed in writing that
  the adjustment model was fitted on 2004-2025 data; the 2026 files carry this tag.
- E4: secondary populations (`ibrs_flag`, `all`) are descriptive and are not interpreted for or against SOFT. The
  Met-excluded pair removes Metropolitan Police rows from training only; evaluation uses all `concordant_ibrs` rows.
- E3 is not a selection experiment: ranking (AP) and calibration (Brier) are reported separately.
- Dummy calibration slope: the prior-only Dummy model predicts the same probability for every row, so logit(p) has no
  variation and the slope of the calibration regression cannot be estimated. It is undefined (NaN in the original
  records), not zero: JSON files write it as `null` and CSV files leave the cell empty. Every JSON file here is standard
  JSON (no `NaN` or `Infinity`). The calibration intercept is still defined, because it is estimated with the slope fixed
  at 1.

## Not included

- SHAP and PDP/ICE results and figures (pending confirmation of the underlying arrays).
- Figures that need row-level predictions, trained models or data (HGB iteration curve, decision-tree figures,
  exploratory data analysis figures).
- E4 reliability diagrams: not redrawn from the recorded aggregates. The original study drew them during the E4 runs;
  of the recorded E4 aggregates only the archived 2026 summaries keep the reliability bins; the 2024-2025 cell
  summaries with bins are not part of them. A new E4 run draws these diagrams under `runs/`
  (`src/label_sensitivity/analysis.plot_reliability`).
- `perm_indices.npz`: `python -m scripts.explainability.permutation_importance` regenerates the same permutation indices.
- Raw data, row-level predictions, trained models and the 2026 test inputs.
