# Methodology

This page summarises the design of the study: data, target, cohorts, splits, models, selection rules, evaluation and
the four experiments. The recorded results are in [`results/`](../results/README.md); how to repeat the runs is in
[reproduction.md](reproduction.md).

## Data and unit of observation

The data are the DfT Road Safety Open Data (STATS19) `collision`, `vehicle` and `casualty` files for 2021-2025 and the
provisional files for January-June 2026 ([DATA_LICENSE.md](../DATA_LICENSE.md)). One row is one casualty, with the
attributes of its collision and of the vehicle it is linked to (`src/data/join_stats19_tables.py`). The 2021-2025
development table has 652,821 casualties.

## Target and labels

- `y_raw` (the KSI target): 1 if the recorded police severity is fatal or serious, 0 if slight.
- `y_soft`: 1 for a fatality, otherwise DfT's casualty-level probability that the injury would have been recorded as
  serious under an injury-based reporting system (`casualty_adjusted_severity_serious`). It is used only as a training
  label in the E4 SOFT arm. A row whose probability is missing or outside [0, 1] is kept and flagged; E4 drops it from
  SOFT training.

Both rules are in `src/labels/soft_target.py`. Label and cohort columns are forbidden as features; the runner refuses
them.

## Cohorts

Police forces moved to injury-based reporting systems (IBRS) at different dates, which changes how severity is
recorded. Each casualty is assigned to a cohort (`src/labels/target_cohort_split.py`, `src/labels/ibrs_flag_audit.py`):

- `concordant_ibrs`: the record carries the injury-based flag and its police force had officially adopted an
  injury-based system in that month (official DfT adoption table);
- `concordant_non_ibrs`: no flag and no official adoption yet;
- `discordant`: the flag and the official calendar disagree, plus two forces with a fixed rule.

Models are trained on all cohorts. Evaluation, selection and calibration use `concordant_ibrs`, so that the evaluation
label comes from injury-based recording in every period.

## Splits

| Split | Years | Rows (all cohorts) | Evaluation rows (`concordant_ibrs`) | Role |
|---|---|---:|---:|---|
| train | 2021-2023 | 396,666 | - | model fitting |
| val | 2024 | 128,272 | 101,193 | candidate, family and threshold selection; calibration fitting |
| seen_2025 | 2025 | 127,883 | 110,093 | descriptive period; it was seen in an earlier pilot study |
| test_2026 | January-June 2026 | - | 58,740 | final temporal test, opened after the models were fixed |

The split is temporal. 2024 values are not independent evidence of performance, because 2024 was used for selection.
2025 was looked at in a pilot study before this project and is therefore reported only descriptively. The 2026 test
rows are the `concordant_ibrs` casualties of collisions dated 1 January to 30 June 2026; ten 2026 records with an
invalid severity code (-1) were removed before labelling (`src/final_test/filter_invalid_severity_2026.py`).

## Features and preprocessing

35 features describe the collision (road, junction, speed limit, conditions, time), the vehicle and the casualty
(`src/config.py`). The code map from the DfT data guide turns codes such as -1 and "unknown" into missing values, while
structurally not-applicable values (for example junction control away from a junction) get their own code. The feature
list, the rare-category map and every imputation value are learned from training rows only
(`src/data/preprocessing.py`, `scripts/feature_selection/`).

Missing-data strategies (`build_preprocessor`):

- **S0**: median for numeric features, mode for categorical features;
- **S1**: S0 plus missingness indicator columns;
- **S2**: no imputation; missing values stay NaN and HGB handles them natively (HGB only).

## Models and candidate selection (E1)

| Family | Candidates (configs in `configs/e1_model_comparison/`) | Selected |
|---|---|---|
| Logistic regression | C = 1e-5, 1e-4, 1e-3, 1 (one-hot, scaled) | C = 1 (`E1_lr_baseline`) |
| Decision tree | max depth 8, 12, unlimited with 50 samples per leaf; unrestricted baseline | depth 8 (`E1_dt_d8_l50`) |
| Random forest | ordinal codes with 50 or 20 samples per leaf, one-hot with 20, default baseline | `E1_rf_ord_l20` |
| HGB | learning rate 0.05 or 0.1 with 15 or 31 leaves, 300 iterations; default baseline | `E1_hgb_lr005_l31` |
| Dummy | class prior | reference only |

All runs go through one runner (`src/runner.py`): one config is one fit, preprocessing is fitted on training rows
only, model seed 42. HGB runs without early stopping, so every candidate is trained for its full number of iterations.

**Simplicity rule** (`src.evaluation.bootstrap.select_by_simplicity`), on 2024 validation `concordant_ibrs`:
the reference is the candidate with the highest AP; every other candidate is kept in a set S if the 95% paired
bootstrap interval of AP(reference) - AP(candidate) contains zero; the simplest member of S is selected. The same rule
chose the family (simplicity order: logistic regression, decision tree, random forest, HGB). It is a preference for
simpler models, not a test of equivalence.

**Main model:** HGB (`E1_hgb_lr005_l31`, strategy S0, natural class balance) was selected across families on 2024 and
fixed before the test data were opened. E2-E4 are sensitivity experiments around it.

## Evaluation

- **Average precision (AP)** is the primary ranking metric; Brier score, ROC AUC, expected calibration error, the
  calibration intercept and slope, precision, recall and F1 are reported as well.
- **Threshold**: chosen on 2024 validation to maximise F1 and frozen for 2026.
- **Uncertainty**: 95% percentile intervals of a collision-cluster bootstrap (casualties of one collision are resampled
  together), B = 1000, seed 20261128, paired across models.
- **Calibration slope**: undefined for the prior-only Dummy model, whose predictions are constant (`null` in the JSON
  files of `results/`, an empty cell in their CSV files; new runs record `NaN`).

## Missing data (E2) and class balancing (E3)

E2 repeats the main HGB configuration with S1 and S2 and applies the simplicity rule in the order S0, S2, S1. On 2024
S0 was below the best strategy (S1) by 0.0114 (0.0098-0.0131), S2 was within the interval, and S2 was selected. The
main model stayed HGB-S0: it had been fixed in E1, and the S2 advantage on 2024 was recorded as an E2 finding with the
caveat that it might not hold in a new period. E3 compares random undersampling and balanced class weights with
natural sampling; it is not a selection experiment, and ranking (AP) and calibration (Brier) are reported separately.

## Label sensitivity (E4)

E4 asks whether training on the DfT adjustment probability instead of the recorded severity changes the probabilistic
accuracy of the model.

- **Arms**: HARD = the E2 run `E2_hgb_S2` (trained on `y_raw`, reused without refitting after a training-fingerprint
  check); SOFT = `E4_hgb_S2_soft`, the same configuration trained on `y_soft`. Each training row with a fractional
  probability p becomes two weighted rows (positive with weight p, negative with weight 1 - p), so that the weighted
  log-loss equals the soft-label cross-entropy; preprocessing is fitted on the original rows, and predictions are made
  on the original rows.
- **Met-excluded pair** (`E4C_hgb_S2_hard`, `E4C_hgb_S2_soft`): both arms trained without Metropolitan Police
  training rows; evaluation on all `concordant_ibrs` rows.
- **Comparisons**: the primary measure is Brier(HARD) - Brier(SOFT) before recalibration; supporting: both arms after
  Platt scaling; control: HARD with an intercept-only recalibration against uncalibrated SOFT; descriptive:
  AP(SOFT) - AP(HARD). Calibration parameters are fitted once on 2024 validation `concordant_ibrs` (`y_raw`) and
  applied unchanged to every period.
- **Evaluation label**: both arms are evaluated against `y_raw`.
- **Periods**: 2024 (in-sample for calibration), 2025 and its January-June subset (descriptive), 2026 (primary
  evidence). Secondary populations (`ibrs_flag`, all records) are reported in full but are descriptive and are not
  interpreted for or against SOFT.
- **Leakage**: the DfT adjustment model has seen 2024 and 2025, so these periods carry an indirect leakage risk for
  the SOFT arm. For 2026 the original analysis was conditional on DfT confirming that its adjustment model contains no
  2026 data. DfT later confirmed in writing that the probabilities in the 2021-2025 files come from a model fitted on
  2004-2025 data, that the 2025 values contain no 2026 data and have not changed since their first publication, and
  that earlier versions of the probabilities are not publicly archived.

The result is a comparison of two training labels for one model class, cohort and period; it does not show why the
difference arises and is not causal.

## Explainability

Grouped permutation importance (`src/xai/permutation.py`, `scripts/explainability/permutation_importance.py`):
features that describe one concept are permuted together (for example the casualty role group), consistently with the
level (collision, vehicle, casualty) of each group, on 20,000 casualties sampled by collision from 2024
`concordant_ibrs`, with 5 repeats and seed 20261128. The score is the loss of AP (and, for the E4 pair, also the
increase of the Brier score). Spearman correlations and top-10 overlaps between models are descriptive. SHAP and
PDP/ICE analyses exist in `scripts/explainability/`, but their results are not part of `results/`.

## Final test protocol (2026)

The models, thresholds, calibration parameters and E4 settings were fixed on development data before any 2026 value
was read. Each of the ten recorded models, and the two Met-excluded E4 runs, was then evaluated once on the 2026 test
table, and E4 was analysed on these predictions. The original study recorded each test access in an access log. In this repository a final-test run
needs the release integrity record and a sealed reproduction record and writes its own access log
([validation.md](validation.md#release-integrity-and-reproduction-records)).

## Number of model fits

The study used 24 model fits, a number fixed in advance as a limit on experimentation: 17 in E1 (four candidates for
each of the four families and one Dummy), 2 in E2 (S1, S2), 2 in E3, 1 SOFT run in E4 and 2 Met-excluded runs. The E4
HARD arm reuses an E2 run. Final-test evaluations, permutation importance and the E4 analyses do not train models.
The code does not enforce this limit. In the recorded logistic regression runs no technical solver fallback was needed.

## Limitations

- 2026 covers January-June only and comes from provisional data.
- Evaluation is restricted to the `concordant_ibrs` cohort; results may differ for other recording regimes.
- 2024 was used for selection and calibration, and 2025 was seen in a pilot study; only 2026 is independent.
- The 2025 January-June subset covers the same calendar months as the 2026 test period, but it does not equalise the
  record composition, provisional status or reporting-system changes.
- E4 covers one model class (HGB-S2); the SOFT arm's two-row representation is part of what is compared.
- Earlier versions of the DfT adjustment probabilities are not public, so the analysis can be repeated exactly only
  with the file versions used here.
- Permutation importance describes the models, not causes of injury severity.
