# Model runs and analysis scripts

Run from the repository root: `python -m scripts.model_comparison.<script>`. Input and output paths are in `_paths.py`;
each can be changed with an environment variable of the same name (`ANALYTIC_TABLE`, `BOOTSTRAP_DIR`, `E1_RUNS_DIR`,
`LR_RUNS_DIR`, `DT_RUNS_DIR`, `DT_PREDS_DIR`, `E2_E3_RUNS_DIR`, `E2_E3_PREDS_DIR`, `FINAL_TEST_DIR`,
`MODEL_COMPARISON_DIR`, `PERMUTATION_DIR`, `HGB_RUNS_DIR`, `RF_DUMMY_RUNS_DIR`). Data and model files are not
included.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_train_e1_models <family>` | E1 runs: `configs/e1_model_comparison/E1_<family>_*.json` (hgb, rf, dummy) |
| 2 | `02_within_family_selection <family>` | Candidate selection within a family (collision-cluster bootstrap) |
| 3 | `03_hgb_iteration_curve` | HGB iteration-AP curve (overfitting) |
| 4 | `04_rf_train_validation_plot` | Train vs validation AP of the RF candidates (overfitting) |
| 5 | `05_cross_family_selection` | Table of the four models and the selection across families |
| 6 | `06_model_comparison_plot` | Validation AP with 95% intervals |
| 7 | `07_permutation_importance_plots` | Permutation importance figures |
| 8 | `python -m src.final_test.setup run ...`, then `python -m scripts.final_test.evaluate_final_test <release_integrity.json> <run_root> <models folder> <output folder>` | Setup of the 2026 run root (sealed reproduction record), then the 2026 final test of the recorded models (each config once) |
| 9 | `08_final_test_analysis`, `09_final_test_vs_validation_plot` | 2026 bootstrap intervals, paired differences, 2024 vs 2026 figure |
