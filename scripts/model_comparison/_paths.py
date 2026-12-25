"""File paths of the model-run scripts. Run from the repository root; every path can be changed with an environment
variable of the same name. New runs write under runs/; the recorded results of the study are in results/ and are
never a default output folder."""
import os

E = os.environ.get
ANALYTIC_TABLE = E("ANALYTIC_TABLE", "data/processed/analytic/analytic_table_dev.parquet")  # not included
BOOTSTRAP_DIR = E("BOOTSTRAP_DIR", "runs/bootstrap_cells")                  # output of make_bootstrap_cells
E1_RUNS_DIR = E("E1_RUNS_DIR", "runs/e1_model_comparison")                  # runner output of the E1 HGB/RF/Dummy runs
LR_RUNS_DIR = E("LR_RUNS_DIR", "runs/e1_logistic_regression")               # runner output of the LR runs
DT_RUNS_DIR = E("DT_RUNS_DIR", "runs/e1_decision_tree")                     # runner output of the decision tree runs
DT_PREDS_DIR = E("DT_PREDS_DIR", f"{DT_RUNS_DIR}/preds")
E2_E3_RUNS_DIR = E("E2_E3_RUNS_DIR", "runs/e2_e3_missing_data_and_balancing")
E2_E3_PREDS_DIR = E("E2_E3_PREDS_DIR", f"{E2_E3_RUNS_DIR}/preds")
FINAL_TEST_DIR = E("FINAL_TEST_DIR", "runs/final_test")                     # runner output of the 2026 final test
MODEL_COMPARISON_DIR = E("MODEL_COMPARISON_DIR", E1_RUNS_DIR)               # family_selection.json, ap_ci.json, figure
PERMUTATION_DIR = E("PERMUTATION_DIR", "runs/explainability/permutation")
HGB_RUNS_DIR = E("HGB_RUNS_DIR", E1_RUNS_DIR)
RF_DUMMY_RUNS_DIR = E("RF_DUMMY_RUNS_DIR", E1_RUNS_DIR)
