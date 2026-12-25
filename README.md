# Predicting injury severity in STATS19 road casualties

How well can tabular machine learning models tell serious and fatal injuries from slight ones in Great Britain's
police-reported road casualty data, and how much do the answers depend on the severity label, on how missing values
are handled and on class balancing?

**Explore the results.** The [research walkthrough](notebooks/01_research_walkthrough.ipynb) covers model selection,
missing data, class balancing, calibration and performance on the 2026 holdout. The notebook runs directly from the
published aggregate results, without raw data or trained models.

- **Unit of observation:** one injured person (casualty) in a reported road collision, with the collision and vehicle
  attributes joined to it.
- **Target:** KSI, killed or seriously injured (fatal or serious = 1, slight = 0), from the recorded police severity.
- **Data:** UK Department for Transport (DfT) Road Safety Open Data (STATS19). Training 2021-2023 (396,666 casualties),
  validation 2024, final test January-June 2026 (provisional data). Evaluation uses the `concordant_ibrs` cohort:
  casualties recorded with the injury-based reporting flag in a month in which their police force had officially
  adopted an injury-based reporting system. 2025 is reported as a descriptive period only.
- **Scope:** logistic regression, decision tree, random forest, histogram gradient boosting (HGB) and a prior-only
  Dummy baseline on 35 features (E1); missing-data strategies (E2); class balancing (E3); training on the recorded
  label (HARD) versus DfT's severity adjustment probability (SOFT) (E4); grouped permutation importance.

**Headline finding.** The main model, HGB with median/mode imputation (HGB-S0), was fixed on 2024 validation data
before the 2026 test data were opened. On the 2026 test set it reached an average precision (AP) of **0.449**
(95% collision-cluster bootstrap interval 0.439-0.458; KSI share 23.3%) and a Brier score of 0.158, against an AP of
0.435 (0.428-0.442) on 2024 validation. The four model families kept the same order on 2026 as on 2024. In the label
experiment, training on the recorded label (HARD) gave a lower Brier score than training on the DfT adjustment
probability (SOFT) on 2026: Brier(HARD) - Brier(SOFT) = **-0.00144** (-0.00166 to -0.00123), the reverse of the small
SOFT advantage seen on 2024 and 2025.

![AP of the five E1 models on 2024 validation and on the 2026 test set, with 95% bootstrap intervals](results/final_test_2026/test2026_vs_val2024.png)

## Results

All numbers below come from the recorded results in [`results/`](results/README.md). Intervals are 95% percentile
intervals of the paired collision-cluster bootstrap (B = 1000).

**Model comparison (E1).** Within each family the candidate was chosen on 2024 validation AP with a simplicity rule
(the simplest candidate whose AP is not clearly below the best one), and the same rule was applied across families.

| Model (selected candidate) | AP, validation 2024 | AP, test 2026 | Brier, test 2026 |
|---|---:|---:|---:|
| HGB, main model (`E1_hgb_lr005_l31`) | 0.435 (0.428-0.442) | 0.449 (0.439-0.458) | 0.158 |
| Random forest (`E1_rf_ord_l20`) | 0.427 (0.420-0.434) | 0.444 (0.435-0.453) | 0.159 |
| Logistic regression (`E1_lr_baseline`) | 0.401 (0.395-0.408) | 0.421 (0.412-0.430) | 0.163 |
| Decision tree (`E1_dt_d8_l50`) | 0.390 (0.384-0.397) | 0.408 (0.400-0.417) | 0.163 |
| Dummy, prior only (`E1_dummy_prior`) | 0.220 (0.217-0.223) | 0.233 (0.229-0.237) | 0.180 |

HGB was selected because the paired AP difference to the random forest excluded zero on 2024 validation
(HGB - RF = 0.0080, 0.0060-0.0099). On 2026 the difference was 0.0043 (0.0015-0.0071). Ten recorded models were
evaluated once each on 2026, including the E2-E4 sensitivity runs; their 2026 results were not used to select
anything, and some of them have a higher 2026 AP than the main model
([final test table](results/final_test_2026/final_test_table.csv)).

**Missing data (E2) and class balancing (E3).** S0 imputes the median (numeric) or mode (categorical), S1 adds
missingness indicators to S0, and S2 leaves missing values as NaN for HGB's native missing-value support. On 2024
validation S1 and S2 had a higher AP than S0, and the simplicity rule selected S2 within E2. This did not change the
main model, which stayed HGB-S0 as fixed in E1; E2 is reported as a sensitivity result, and S2 is the strategy used in
E4. Undersampling and class weights lowered validation AP (by 0.0098 and 0.0038) and raised the Brier score by about
0.050, as their predicted probabilities moved well above the observed KSI share (mean prediction 0.43 against 0.22).
Details: [`results/missing_data_and_balancing/`](results/missing_data_and_balancing/).

**Label sensitivity (E4).** The main comparison is between two HGB-S2 models with the same settings: HARD, trained on
the recorded severity, and SOFT, trained on DfT's casualty-level severity adjustment probability (1 for fatalities).
Both are evaluated against the recorded label in `concordant_ibrs`. The primary measure is
Brier(HARD) - Brier(SOFT) before recalibration, so a negative value favours HARD.

| Period | Brier(HARD) - Brier(SOFT) | Note |
|---|---:|---|
| 2024 validation | +0.00037 (+0.00024 to +0.00048) | used for selection and calibration; indirect leakage risk |
| 2025 | +0.00050 (+0.00039 to +0.00061) | seen in a pilot study; indirect leakage risk |
| 2026 test (primary) | -0.00144 (-0.00166 to -0.00123) | final test, favours HARD |

The DfT adjustment model has seen 2024 and 2025, so the development periods carry an indirect leakage risk for the
SOFT arm. For 2026 the original analysis was conditional; DfT later confirmed in writing that the adjustment model was
fitted on 2004-2025 data and contains no 2026 data. E4 is a comparison of two training labels for one model, not a
causal analysis. Details: [`results/label_sensitivity/`](results/label_sensitivity/) and
[docs/methodology.md](docs/methodology.md#label-sensitivity-e4).

**Explainability.** Grouped permutation importance on a 2024 validation sample ranks the casualty role group and
casualty type highest for HGB. The error bars are the standard deviation of five repeats, not confidence intervals,
and importance is not causal.

![Grouped permutation importance of the HGB main model, top 15 feature groups](results/explainability/permutation/hgb_permutation_top15.png)

## Repository layout

| Path | Contents |
|---|---|
| `src/` | data join, labels and cohorts, preprocessing, model adapters, experiment runner, evaluation and bootstrap, calibration, label-sensitivity (E4) and final-test modules |
| `scripts/` | command-line steps of the study (feature evidence, model runs and selection, decision tree, E2/E3, explainability, final test) |
| `configs/` | one JSON file per training run (E1-E4) and the run plans |
| `integrity/` | release integrity record of the 2026 final test: config hashes, frozen thresholds, E4 calibration, and SHA-256 values of the models, the E4 development predictions, the code and the raw data |
| `results/` | recorded aggregate results of the study, in English ([`results/README.md`](results/README.md)) |
| `notebooks/` | [research walkthrough](notebooks/01_research_walkthrough.ipynb) of the published results, its plotting module and its own `requirements.txt` |
| `docs/` | [methodology](docs/methodology.md), [reproduction](docs/reproduction.md), [validation](docs/validation.md) |
| `tests/` | synthetic tests and an optional comparison using local 2024 validation rows |

## Installation

Python 3.12 or 3.13. All commands run from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

`requirements.txt` pins the package versions of the recorded runs (scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5).
A clean checkout needs no study data. One optional test runs only when all five local development files are
present. It uses 2024 validation rows and never reads 2026 observations. See the
[test status](docs/validation.md#test-status).

## Research walkthrough notebook

**View.** The [notebook](notebooks/01_research_walkthrough.ipynb) is saved with its tables and charts, so it can be read on
GitHub without installing anything.

**Run.** Use Python 3.12 or 3.13 and a complete copy of the repository. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r notebooks/requirements.txt
```

This is enough for the notebook, but not for the tests or the study pipeline. If you have already followed
[Installation](#installation), activate that environment and run only the last command: both files pin the same versions
of the analysis packages.

Open the notebook in VS Code with Jupyter support, or in a Jupyter interface that you have installed separately, and
select the Python environment above as the kernel. The requirements include the kernel, but no Jupyter interface. If a
separately installed interface does not list the environment, activate it and run
`python -m ipykernel install --user --name stats19`.

The notebook reads aggregate files from `results/` and `integrity/`, recalculates some of the measures and draws the
charts. It does not train models or repeat the experiments, and row-level predictions are not included.

## Reproduction

- **Inspect the results.** The tables and figures in `results/` are available immediately. The study used the
  original code. This repository contains its English rewrite, including the plotting functions. A separate
  conversion step transferred the original aggregate results into the published files.
- **Repeat the study.** The development pipeline requires the raw STATS19 files and 24 model fits. The 2026
  final test requires the original trained models. The E4 analysis also requires the original development
  predictions. The repository includes only their checksums in the
  [release integrity record](integrity/release_integrity.json). A new run must match those checksums exactly.
  See the [reproduction guide](docs/reproduction.md) for the required inputs and the limits of this release.

The reproduction record of a run checks that the local files of that run agree with each other, with the code and with
the integrity record; it cannot prove their authenticity when the files and the record were changed together
([details](docs/validation.md#release-integrity-and-reproduction-records)). New runs write under `runs/` and never into
`results/`.

## Data and licence

The data are not included. Source: DfT Road Safety Open Data (STATS19),
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data, published under the Open Government
Licence v3.0. Contains public sector information licensed under the Open Government Licence v3.0. This is an
independent research project; it is not affiliated with or endorsed by DfT, and its results are not official
statistics. See [DATA_LICENSE.md](DATA_LICENSE.md).

| Content | Licence |
|---|---|
| Source code and the other repository files: `src/`, `scripts/` (except `scripts/model_comparison/README.md`, which is documentation; see the next row), `tests/`, `configs/`, `integrity/`, `requirements.txt`, `notebooks/plotting.py`, `notebooks/requirements.txt`, the Python code cells of `notebooks/01_research_walkthrough.ipynb` and the repository settings | MIT License ([LICENSE](LICENSE)) |
| Original results and documentation: `results/`, `docs/`, this README, `results/README.md`, `scripts/model_comparison/README.md`, [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [DATA_LICENSE.md](DATA_LICENSE.md), and the original text, charts, result tables and other analysis outputs in `notebooks/01_research_walkthrough.ipynb` | CC BY 4.0 ([LICENSE-CC-BY-4.0.md](LICENSE-CC-BY-4.0.md)) |
| STATS19 data and the DfT data guide, and values reproduced from them | Open Government Licence v3.0, attribution kept ([DATA_LICENSE.md](DATA_LICENSE.md)) |
| Third-party packages installed through `requirements.txt` or `notebooks/requirements.txt` | their own licences |

The notebook file contains both code and documentation, so no single licence applies to the whole file. The project
licences do not cover the STATS19 data or other third-party content. The contributions of the three
authors are described in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
