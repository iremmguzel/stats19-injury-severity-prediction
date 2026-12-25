# Predicting injury severity in STATS19 road casualties

How well can machine learning tell people who were killed or seriously injured on Great Britain's roads from those with
slight injuries? This project compares four model families on police-reported data and tests how much the answer depends
on missing values, class balancing and the severity label.

For a guided tour with charts, start with the [research walkthrough notebook](notebooks/01_research_walkthrough.ipynb).

## Key findings

| Question | Answer | Evidence |
|---|---|---|
| Which model ranks casualties best? | **Histogram gradient boosting (HGB)**, in 2024 and again in 2026 | 2026 AP **0.449**, against 0.233 for a baseline without features |
| Does it help to keep missing values visible? | **Yes in 2024, unclear in 2026** | AP +0.011 in 2024; +0.002 in 2026, with intervals that include zero |
| Does class balancing help? | **No** | lower AP, and predicted probabilities about twice the observed rate |
| Do adjusted severity labels give better probabilities? | **Not in the final test** | small Brier score gain in 2024 and 2025, reversed in 2026 |

*Average precision (AP) measures ranking: higher is better, and a model without information scores the share of serious
and fatal casualties. The Brier score measures the error of the predicted probabilities: lower is better.*

![AP of the five models on 2024 validation and on the 2026 test set, with 95% bootstrap intervals](results/final_test_2026/test2026_vs_val2024.png)

## Study at a glance

| Aspect | Details |
|---|---|
| **Data** | STATS19 Road Safety Open Data, UK Department for Transport (DfT) |
| **One row** | one injured person, with the attributes of the collision and the vehicle |
| **Target** | KSI, killed or seriously injured: fatal or serious = 1, slight = 0, as recorded by the police |
| **Features** | 35, describing the collision, the vehicle and the casualty |
| **Models** | logistic regression, decision tree, random forest, HGB, and a Dummy baseline that predicts the class prior |
| **Evaluated on** | the `concordant_ibrs` cohort: casualties recorded with the injury-based reporting flag in a month in which their police force had officially adopted such a system |

The split follows time. The main model was fixed on 2024 data before the 2026 test data were opened.
Training uses all cohorts; the other counts below are `concordant_ibrs` casualties.

```mermaid
flowchart LR
    train["<b>Train</b><br/>2021-2023<br/>396,666 casualties"]
    val["<b>Select and calibrate</b><br/>2024<br/>101,193 casualties"]
    test["<b>Final test</b><br/>January-June 2026<br/>58,740 casualties"]
    seen["<b>Describe only</b><br/>2025<br/>110,093 casualties"]
    train --> val
    val -->|models fixed| test
    val -.-> seen
```

## Results

The numbers come from the recorded files in [`results/`](results/README.md). Brackets show 95% percentile intervals
from a paired bootstrap that resamples whole collisions (B = 1000).

### Model comparison (E1): HGB stayed ahead in 2026

| Model | AP, validation 2024 | AP, test 2026 | Brier, test 2026 |
|---|---:|---:|---:|
| **HGB (main model)** | **0.435** (0.428-0.442) | **0.449** (0.439-0.458) | **0.158** |
| Random forest | 0.427 (0.420-0.434) | 0.444 (0.435-0.453) | 0.159 |
| Logistic regression | 0.401 (0.395-0.408) | 0.421 (0.412-0.430) | 0.163 |
| Decision tree | 0.390 (0.384-0.397) | 0.408 (0.400-0.417) | 0.163 |
| Dummy (prior only) | 0.220 (0.217-0.223) | 0.233 (0.229-0.237) | 0.180 |

**Selection:** A simplicity rule picked the simplest candidate whose 2024 AP was not clearly below the best one, first
within each family and then across families.

**Margin:** HGB led the random forest by 0.0080 (0.0060-0.0099) in 2024 and by 0.0043 (0.0015-0.0071) in 2026.

**Final test:** Ten recorded models were evaluated once each on 2026, including the E2-E4 sensitivity runs. Some of those
have a higher 2026 AP than the main model, but no 2026 result was used to select anything
([full table](results/final_test_2026/final_test_table.csv)).

### Missing data (E2): the 2024 gain was not clear in 2026

The same HGB model was trained with three ways of handling missing values.

| Strategy | AP, validation 2024 | AP, test 2026 |
|---|---:|---:|
| S0: impute the median or mode (main model) | 0.435 | 0.449 (0.439-0.458) |
| S1: S0 plus missingness indicators | 0.446 | 0.450 (0.442-0.459) |
| S2: leave missing values to HGB | 0.446 | 0.450 (0.441-0.460) |

In 2024, S1 and S2 both ranked casualties better than S0, and the simplicity rule selected S2 within E2. In 2026 the gain
of S2 over S0 was only 0.0016 (-0.0007 to 0.0040). The main model stayed HGB-S0, as fixed in E1. E2 is a sensitivity
result, and S2 is the strategy used in E4.

### Class balancing (E3): probabilities moved away from the observed rate

| Training data | AP, 2024 | Brier, 2024 | Mean prediction (observed: 0.220) |
|---|---:|---:|---:|
| Natural class shares (main model) | 0.435 | 0.152 | 0.194 |
| Random undersampling | 0.425 | 0.202 | 0.429 |
| Class weights | 0.431 | 0.202 | 0.429 |

Both methods lowered AP, by 0.0098 and 0.0038, and raised the Brier score by about 0.050. In the chart, a well-calibrated
model follows the diagonal.

<img src="results/missing_data_and_balancing/e3_calibration.png" width="560" alt="Calibration of HGB with natural class shares, undersampling and class weights on 2024 validation">

### Label sensitivity (E4): adjusted labels lost their advantage in 2026

Police forces record severity in different ways, so DfT publishes a probability that each injury would have been recorded
as serious under injury-based reporting. E4 trains the same HGB-S2 model twice: **HARD** uses the recorded label and
**SOFT** uses the DfT probability (1 for fatalities). Both are evaluated against the recorded label.

| Period | Brier(HARD) - Brier(SOFT) | Lower error | Role of the period |
|---|---:|---|---|
| 2024 | +0.00037 (+0.00024 to +0.00048) | SOFT | used for selection and calibration |
| 2025 | +0.00050 (+0.00039 to +0.00061) | SOFT | seen in a pilot study |
| **2026** | **-0.00144** (-0.00166 to -0.00123) | **HARD** | **final test, primary result** |

All differences are small. In 2026, recalibrating both models with Platt scaling reduced the difference to -0.00039
(-0.00055 to -0.00025), and SOFT had a slightly higher AP, by 0.0019 (0.0006-0.0032). More comparisons are in
[`results/label_sensitivity/`](results/label_sensitivity/) and the
[methodology](docs/methodology.md#label-sensitivity-e4).

### Explainability: the casualty's role and type mattered most

On a 2024 validation sample, shuffling the casualty role features or the casualty type reduced the AP of HGB far more
than any other feature group. The lines show the standard deviation of five repeats, not confidence intervals.

<img src="results/explainability/permutation/hgb_permutation_top15.png" width="760" alt="Grouped permutation importance of the HGB main model on a 2024 validation sample, top 15 feature groups">

## Limitations

| Area | What to keep in mind |
|---|---|
| **Test period** | 2026 covers January to June only and uses provisional data. |
| **Development periods** | 2024 was used for selection and calibration, and 2025 was seen in a pilot study. Neither is independent evidence of performance. |
| **Label experiment** | The DfT adjustment model has seen 2024 and 2025, so these periods carry an indirect leakage risk for SOFT. The 2026 analysis was originally conditional; DfT later confirmed in writing that its model was fitted on 2004-2025 data and contains no 2026 data. |
| **Cohort** | Results may differ for casualties recorded outside `concordant_ibrs`. |
| **Interpretation** | Feature importance and the label comparison are not causal. |

## Getting started

To read the results, open the [notebook](notebooks/01_research_walkthrough.ipynb) on GitHub. It is saved with its tables
and charts, so nothing has to be installed.

### Installation

Use Python 3.12 or 3.13 and run all commands from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
```

| Goal | Install | Then |
|---|---|---|
| Run the notebook | `pip install -r notebooks/requirements.txt` | select this environment as the kernel in VS Code or Jupyter |
| Run the tests or the study code | `pip install -r requirements.txt` | `python -m pytest -q tests` |

Both files pin the same versions of the analysis packages (among them scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.5),
so they can share one environment.

### Running the notebook

The requirements include the kernel, but no Jupyter interface. If a separately installed interface does not
list the environment, activate it and run `python -m ipykernel install --user --name stats19`. The notebook reads the
aggregate files in `results/` and `integrity/`; it needs no raw data and trains no models.

### Running the tests

A clean checkout needs no study data. One optional test runs only when all five local development files are
present. It uses 2024 validation rows and never reads 2026 observations ([test status](docs/validation.md#test-status)).

## Repository layout

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks/) | research walkthrough, its plotting module and its own `requirements.txt` |
| [`results/`](results/README.md) | recorded aggregate results, tables and figures |
| [`docs/`](docs/) | [methodology](docs/methodology.md), [reproduction](docs/reproduction.md), [validation](docs/validation.md) |
| `src/` | data join, labels, preprocessing, models, evaluation, calibration, E4 and final-test modules |
| `scripts/` | command-line steps of the study |
| `configs/` | one JSON file per training run (E1-E4) and the run plans |
| `integrity/` | release integrity record: config hashes, frozen thresholds, E4 calibration and SHA-256 checksums |
| `tests/` | synthetic tests and one optional comparison with local 2024 validation rows |

## Reproduction

| Goal | What it needs |
|---|---|
| Inspect the results | this repository only |
| Repeat the development pipeline | the raw STATS19 files and 24 model fits |
| Repeat the 2026 final test | the raw 2026 files and the original trained models (not included) |
| Repeat the E4 analysis | the inputs above and the original development predictions (not included) |

A repeated run is not guaranteed to match the recorded results exactly. The study used the original code; this repository
contains its English rewrite, and a separate conversion step transferred the original aggregate results into the
published files. For the missing models and predictions it includes only checksums,
in the [release integrity record](integrity/release_integrity.json); a new run must match them exactly. New runs write
under `runs/` and never into `results/`.

The reproduction record of a run checks that its local files agree with each other, with the code and with the integrity
record. It cannot prove their authenticity when the files and the record were changed together
([details](docs/validation.md#release-integrity-and-reproduction-records)). The
[reproduction guide](docs/reproduction.md) lists the required inputs and the limits of this release.

## Data and licence

The data are not included. Source: DfT Road Safety Open Data (STATS19),
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data. Contains public sector information licensed
under the Open Government Licence v3.0. This is an independent research project; it is not affiliated with or endorsed by
DfT, and its results are not official statistics.

| Content | Licence |
|---|---|
| Code, including the notebook's Python cells | MIT License ([LICENSE](LICENSE)) |
| Results, documentation, and the notebook's text, charts and tables | CC BY 4.0 ([LICENSE-CC-BY-4.0.md](LICENSE-CC-BY-4.0.md)) |
| STATS19 data and values reproduced from them | Open Government Licence v3.0 ([DATA_LICENSE.md](DATA_LICENSE.md)) |

<details>
<summary>Exact scope of each licence</summary>

| Content | Licence |
|---|---|
| Source code and the other repository files: `src/`, `scripts/` (except `scripts/model_comparison/README.md`, which is documentation; see the next row), `tests/`, `configs/`, `integrity/`, `requirements.txt`, `notebooks/plotting.py`, `notebooks/requirements.txt`, the Python code cells of `notebooks/01_research_walkthrough.ipynb` and the repository settings | MIT License ([LICENSE](LICENSE)) |
| Original results and documentation: `results/`, `docs/`, this README, `results/README.md`, `scripts/model_comparison/README.md`, [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [DATA_LICENSE.md](DATA_LICENSE.md), and the original text, charts, result tables and other analysis outputs in `notebooks/01_research_walkthrough.ipynb` | CC BY 4.0 ([LICENSE-CC-BY-4.0.md](LICENSE-CC-BY-4.0.md)) |
| STATS19 data and the DfT data guide, and values reproduced from them | Open Government Licence v3.0, attribution kept ([DATA_LICENSE.md](DATA_LICENSE.md)) |
| Third-party packages installed through `requirements.txt` or `notebooks/requirements.txt` | their own licences |

The notebook file contains both code and documentation, so no single licence applies to the whole file. The project
licences do not cover the STATS19 data or other third-party content.

</details>

## Authors

The team agreed on the study design, the shared modelling rules and the final test protocol together.

| Author | Study foundations | Models and experiments | Evaluation and release |
|---|---|---|---|
| **Alviola Permatasari** | Experiment runner, metrics, bootstrap | Random forest, HGB, Dummy baseline | Explainability, 2026 final test of the ten recorded models |
| **İrem Güzel** | Study coordination, target, cohorts, temporal split | Logistic regression, label sensitivity (E4) | English release, research notebook |
| **Mutia Maharani Kusuma** | Data joins, preprocessing, exploratory analysis | Decision tree, missing data (E2), class balancing (E3) | 2026 test table |

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) describes each member's work in detail, including shared files and reviews.
