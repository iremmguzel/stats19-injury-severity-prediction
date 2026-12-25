# Reproduction

There are two levels of reproduction, with very different requirements.

| Level | Needs | Gives |
|---|---|---|
| 1. Inspect the recorded results | this repository only | the tables and figures in [`results/`](../results/README.md), the analysis and plotting code of the study and the tests on synthetic data |
| 2. Repeat the runs | the raw STATS19 files, and for the 2026 test also the original model files, the original development predictions of the E4 arms and the release integrity record | new run outputs under `runs/`, to be compared with `results/` |

Level 2 is not a guaranteed exact reproduction. The raw files may have been revised by DfT since the study, the run
manifests record the package versions of the original machines (Python 3.12 and 3.13), and the comparison of a full
rerun of this code with the recorded results on the real data has not been made yet
([validation.md](validation.md#what-has-not-been-verified-yet)).

All commands run from the repository root, after the installation in the [README](../README.md#installation). Every
command below exists in this repository; arguments in angle brackets are paths you choose. None of these commands
writes into `results/`. Run each command once, in the order given: several steps refuse to write into an output folder
that already holds results.

## Level 1: inspect the recorded results

```bash
python -m pytest -q tests
```

A clean checkout runs the synthetic tests without the study data. If all five development files from step 1
are present, one additional test compares 2024 validation rows. The test suite never reads real 2026 observations.
See the [test status](validation.md#test-status).

The original study produced the aggregate results. A local converter copied those values into `results/` and
used the plotting functions in this repository to redraw the figures. The original records and converter are
kept outside this repository. Level 2 uses the English rewrite of the original analysis code. Its full output
on the real study data has yet to be compared with the original results.

## Level 2: repeat the runs

### Raw data

Download the files from https://www.gov.uk/government/statistical-data-sets/road-safety-open-data and place them as
follows (the names are those of the DfT files used in the study):

```text
data/raw/stats19/2021-2024/dft-road-casualty-statistics-{collision,vehicle,casualty}-{2021,2022,2023,2024}.csv
data/raw/stats19/dft-road-casualty-statistics-{collision,vehicle,casualty}-2025.csv
data/raw/stats19/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx
data/raw/stats19_provisional_2026h1/dft-road-casualty-statistics-{collision,vehicle,casualty}-provisional-2026.csv
```

The 2026 files are needed only for the final test (last section). See [DATA_LICENSE.md](../DATA_LICENSE.md) for the
licence and the note on file versions.

### 1. Development tables (2021-2025)

```bash
python -m src.data.join_stats19_tables data/raw/stats19 data/interim/joined
python -m src.labels.target_cohort_split data/interim/joined/base_table.parquet data/processed/labels
python -m scripts.feature_selection.code_map_and_feature_evidence data/interim/joined/base_table.parquet \
    data/raw/stats19/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx data/processed/feature_selection
python -m src.data.preprocessing data/interim/joined/base_table.parquet data/processed/labels/labels.parquet \
    data/processed/feature_selection/code_map.csv data/processed/analytic
```

The last step writes `data/processed/analytic/analytic_table_dev.parquet`, the input of every training run. The join
and labelling steps stop without writing any output if one of their acceptance checks fails.

### 2. Evaluation populations and bootstrap files

```bash
python -m src.label_sensitivity.populations data/interim/joined/base_table.parquet \
    data/processed/labels/labels.parquet data/processed/label_sensitivity
python -m src.label_sensitivity.bootstrap_membership \
    data/processed/label_sensitivity/e4_canonical_populations.parquet data/processed/label_sensitivity
python -m src.evaluation.make_bootstrap_cells \
    data/processed/label_sensitivity/e4_bootstrap_membership.parquet runs/bootstrap_cells
```

This writes `runs/bootstrap_cells/boot_val.npz` (2024 validation, `concordant_ibrs`), which the E1-E3 selection steps
below read, and the files of the other evaluation cells (B = 1000, seed 20261128). The E4 run of step 5 keeps its own
bootstrap folder, `runs/e4/bootstrap`, and creates the files it needs there itself (`--make-bootstrap`), with the same
bootstrap function, B and seed.

### 3. Model comparison (E1)

```bash
python -m scripts.model_comparison.01_train_e1_models hgb
python -m scripts.model_comparison.01_train_e1_models rf
python -m scripts.model_comparison.01_train_e1_models dummy
python -m src.analysis.run_logistic_regression run configs/run_plans/logistic_regression_plan.json
python -m src.analysis.run_logistic_regression summarize runs/e1_logistic_regression
python -m scripts.decision_tree.train_candidates . data/processed/analytic/analytic_table_dev.parquet runs/e1_decision_tree

python -m scripts.model_comparison.02_within_family_selection hgb
python -m scripts.model_comparison.02_within_family_selection rf
python -m src.analysis.select_logistic_regression_candidate runs/e1_logistic_regression runs/bootstrap_cells/boot_val.npz
python -m scripts.decision_tree.select_candidate . runs/e1_decision_tree runs/bootstrap_cells/boot_val.npz
python -m scripts.decision_tree.plots . runs/e1_decision_tree data/processed/feature_selection/code_map.csv
python -m scripts.model_comparison.03_hgb_iteration_curve
python -m scripts.model_comparison.04_rf_train_validation_plot
python -m scripts.model_comparison.05_cross_family_selection
python -m scripts.model_comparison.06_model_comparison_plot
```

The default folders are in `scripts/model_comparison/_paths.py` and can be changed with environment variables of the
same name. The logistic regression plan runs only on an analytic table whose SHA-256 equals `data_sha256` in the plan,
the hash of the table of the original study. The cross-family step reads the predictions of the candidates selected in
the study (`E1_lr_baseline`, `E1_dt_d8_l50`, `E1_rf_ord_l20`, `E1_hgb_lr005_l31`).

### 4. Missing data (E2) and class balancing (E3)

```bash
python -m scripts.missing_data_and_balancing.train . data/processed/analytic/analytic_table_dev.parquet \
    runs/e2_e3_missing_data_and_balancing configs/e1_model_comparison/E1_hgb_lr005_l31.json
python -m scripts.missing_data_and_balancing.analyze . runs/e2_e3_missing_data_and_balancing \
    runs/e1_model_comparison runs/bootstrap_cells/boot_val.npz
python -m scripts.missing_data_and_balancing.plots runs/e2_e3_missing_data_and_balancing runs/e1_model_comparison
```

The training step takes the main HGB configuration as its reference and changes only the strategy or the sampling; it
writes the four configs to `configs/e2_missing_data/` and `configs/e3_class_balancing/` before running them, with the
same content as the configs in this repository.

### 5. Label sensitivity (E4)

```bash
python -m src.label_sensitivity.exclude_metropolitan_police_from_training
```

This writes the Met-excluded training table
`data/processed/label_sensitivity/analytic_table_dev_met_excluded.parquet`. The three E4 training runs have no
command-line wrapper; they use the experiment runner directly:

```bash
python -c "import json; from src.runner import run_experiment; run_experiment(json.load(open('configs/e4_label_sensitivity/E4_hgb_S2_soft.json')), 'data/processed/analytic/analytic_table_dev.parquet', 'runs/e4_soft')"
python -c "import json; from src.runner import run_experiment; run_experiment(json.load(open('configs/e4_label_sensitivity/E4C_hgb_S2_hard.json')), 'data/processed/label_sensitivity/analytic_table_dev_met_excluded.parquet', 'runs/e4_met_excluded')"
python -c "import json; from src.runner import run_experiment; run_experiment(json.load(open('configs/e4_label_sensitivity/E4C_hgb_S2_soft.json')), 'data/processed/label_sensitivity/analytic_table_dev_met_excluded.parquet', 'runs/e4_met_excluded')"
```

The HARD arm of the main pair is the E2 run `E2_hgb_S2` of step 4. Then, once:

```bash
python -m src.label_sensitivity.run configs/run_plans/label_sensitivity_plan.json --acceptance-check --make-bootstrap
```

This single call first checks every acceptance criterion that needs no result, among them that the HARD arm can be
reused (training fingerprints) and that the four arms are four different runs; if one fails, it stops before anything
is computed. Otherwise it creates the missing bootstrap files in `runs/e4/bootstrap`, checks every bootstrap file
against the evaluation rows, runs every cell and writes the result to `runs/e4/run`; the exit code is 1 if the run is
not accepted. A second call stops because `runs/e4/run` is no longer empty.

### 6. Explainability

```bash
python -m scripts.explainability.permutation_importance data/processed/analytic/analytic_table_dev.parquet \
    runs/explainability/permutation lr=runs/e1_logistic_regression/models/E1_lr_baseline.joblib \
    dt=runs/e1_decision_tree/models/E1_dt_d8_l50.joblib rf=runs/e1_model_comparison/models/E1_rf_ord_l20.joblib \
    hgb=runs/e1_model_comparison/models/E1_hgb_lr005_l31.joblib
python -m scripts.model_comparison.07_permutation_importance_plots
python -m src.label_sensitivity.explainability runs/e2_e3_missing_data_and_balancing/manifests/E2_hgb_S2.json \
    runs/e4_soft/manifests/E4_hgb_S2_soft.json --dest runs/e4/xai
```

The permutation indices (`perm_indices.npz`) are not distributed; the first command regenerates them from the data and
the fixed seed in `runs/explainability/permutation/`. The E4 step (last command) reads the same index file, so it must
run after the first command. `scripts/explainability/shap_analysis.py` and `pdp_ice.py` produce the SHAP and PDP/ICE
analyses; their results are not part of `results/`.

## The 2026 final test

The final test can be repeated only with the original models and, for E4, with the original development predictions of
the E4 arms. A final-test run refuses a model whose SHA-256 differs from the one in the release integrity record
(`integrity/release_integrity.json`, the record named B in
[validation.md](validation.md#release-integrity-and-reproduction-records)); an E4 2026 analysis also refuses
development predictions whose SHA-256 differs from B. Outputs of the Level 2 training runs are therefore not accepted
just because they were produced by this code: only files with exactly the recorded bytes pass. There is no mode for
retrained models. The original model files and development predictions are not distributed with this repository, and
no download location is given. B lists the SHA-256 of each file; a model file is expected as
`<experiment_id>.joblib`, the development predictions at the paths of the E4 plan named below.

The final test of the study covered twelve recorded models: the ten models of the final-test table
([`results/final_test_2026/`](../results/final_test_2026/)) and the two runs of the Met-excluded E4 pair. With B, the
original files and the raw files in place, the setup and the ten models of the table:

```bash
python -m scripts.final_test.prepare_test_table_2026 integrity/release_integrity.json runs/reproduction_2026 \
    data/raw/stats19/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx \
    data/raw/stats19 data/raw/stats19_provisional_2026h1
python -m scripts.final_test.evaluate_final_test integrity/release_integrity.json runs/reproduction_2026 \
    <folder of the original models> runs/final_test
python -m scripts.model_comparison.08_final_test_analysis
python -m scripts.model_comparison.09_final_test_vs_validation_plot
python -m src.label_sensitivity.final_test run configs/run_plans/label_sensitivity_final_test_plan.json \
    --pair main --analysis-id main-1
```

The E4 analysis of the main pair (last command) reads the original development predictions from the paths of the plan
(`runs/e2_e3_missing_data_and_balancing/preds/E2_hgb_S2.csv`, `runs/e4_soft/preds/E4_hgb_S2_soft.csv`).

`evaluate_final_test` runs only the ten models of the table. The Met-excluded pair needs two more final-test runs,
`E4C_hgb_S2_hard` and `E4C_hgb_S2_soft`, in the same output folder; there is no separate command for them, and they use
the same functions (replace `MODELS_DIR` with the folder of the original models). Its E4 analysis then reads the
original development predictions from `runs/e4_met_excluded/preds/`:

```bash
python -c "from scripts.final_test.evaluate_final_test import final_test_configs; from src.final_test.integrity import derived_path, load_integrity_record; from src.runner import run_experiment; b, root = 'integrity/release_integrity.json', 'runs/reproduction_2026'; cfgs = final_test_configs(load_integrity_record(b), 'MODELS_DIR', experiments=['E4C_hgb_S2_hard', 'E4C_hgb_S2_soft']); [run_experiment(c, derived_path(root, 'test_table'), 'runs/final_test', mode='final_test', integrity_record=b, run_root=root) for c in cfgs.values()]"
python -m src.label_sensitivity.final_test run configs/run_plans/label_sensitivity_final_test_plan.json \
    --pair met_excluded --analysis-id met-excluded-1
```

What these steps read, and when:

- **Setup** (the first command; it runs `src.final_test.setup`) checks B, the code and the SHA-256 of every
  raw file, then reads the raw files to derive the development and 2026 tables in a new run root, and seals the
  reproduction record (`runs/reproduction_2026/reproduction_record.json`, the record named D). It writes no target
  summary, metric or prediction. A failed setup leaves the run root unusable; start
  again in a new folder.
- **Before a final-test run** the runner reads only records and hashes: B, D, the code, the config, the threshold, the
  SHA-256 of the test table and of the model file. It then writes the access line to
  `runs/final_test/final_test_access.log`; only after that line is on disk does the model read the 2026 evaluation
  rows.
- **One run per config and output folder:** The runner refuses a config that already has a line in the access log of
  its output folder (whatever the state of that run) and an `experiment_id` that already ran with another config. The
  rule is tied to the log of the output folder, not to the run root: keep one output folder per run root.
- **E4 2026:** Each pair needs completed final-test runs of both arms under the same B and D and verified development
  evidence in B. Every analysis gets its own analysis id and output folder; the access line goes to
  `runs/e4/test_2026/e4_2026_access.log` before any 2026 value is read.
- These outputs are a new reproduction run. They do not replace the recorded final test of the study, whose results
  are in `results/final_test_2026/` and `results/label_sensitivity/final_test_2026/`.
