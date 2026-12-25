# Contributions

This team study examined injury severity in Great Britain's STATS19 road casualty records. The team agreed on the
study design, the shared data and modelling rules, and the final test protocol. The member sections below describe
the original study; the last section describes the preparation of this English release.

## Alviola Permatasari

- Implemented the shared experiment runner, configuration system, metrics, collision-level bootstrap and grouped
  permutation importance. Provided the adapter interface and initial logistic regression template. Implemented the
  decision-tree adapter using Mutia's design.
- Wrote the E1 configuration generator and contributed to the development of the model-run, explainability and
  final-test scripts.
- Designed and ran the random forest and histogram gradient boosting experiments, implemented and ran the Dummy
  baseline, and compared model families. Conducted the original permutation importance, SHAP and PDP/ICE analyses.
- Designed the original final-test lock and evaluated the ten models in the main 2026 results table, including the
  two arms of the main E4 comparison.
- Reviewed the logistic regression, decision-tree and E2/E3 work. Maintained the shared decision log, assembled the
  first combined code package and wrote the original guide to the model-run scripts.
- Wrote the infrastructure, random forest and HGB, overfitting, model selection, explainability and 2026 test results
  sections of the report.

## İrem Güzel

- Coordinated the study and designed the KSI target, reporting cohorts, temporal split, evaluation criteria and the
  HARD versus SOFT label comparison.
- Implemented the labels, soft-label weights, recalibration, logistic regression adapter and candidate selection, and
  the label sensitivity analysis (E4). Ran the logistic regression experiments and prepared the main SOFT
  configuration.
- Trained both E4 models that excluded Metropolitan Police records from training and ran their final tests. Analysed
  both E4 pairs across 2024 validation, the descriptive 2025 period and the January-June 2026 test, and compared the
  permutation importance of the two arms of the main pair.
- Independently checked the joined data, preprocessing, runner and model selection. Rebuilt the 2026 test table
  independently.
- Wrote the introduction, target and cohort, split and metrics, logistic regression, E4 and conclusion sections of
  the report, integrated the team report and assembled the final project package.

## Mutia Maharani Kusuma

- Researched the table structure and joins, the missing-data strategies (S0, S1, S2), the class-balancing methods and
  the feature list.
- Implemented the data joins, source records, quality checks, feature selection, preprocessing, exploratory analysis
  and 2026 test-table construction.
- Designed the decision-tree candidates and their simplicity order. Wrote the training, selection and plotting
  scripts and ran the decision-tree experiments.
- Ran the missing-data (E2) and class-balancing (E3) experiments. Trained the main SOFT model for E4 using the
  configuration prepared by İrem and the same environment as the reused E2 HARD model.
- Reviewed the experiment runner and cohort labelling. Wrote the data, preprocessing, exploratory analysis,
  decision-tree and E2/E3 sections of the report.

## Shared files and runs

| File or run | Contributions |
|---|---|
| `src/models/lr.py` | Implementation: İrem Güzel. Adapter interface and initial template: Alviola Permatasari. |
| `src/models/dt.py` | Code: Alviola Permatasari. Model and candidate parameter design: Mutia Maharani Kusuma. |
| `scripts/model_comparison/README.md` | Original text: Alviola Permatasari. Editing and adaptation for this release: İrem Güzel. |
| E4 SOFT run (`configs/e4_label_sensitivity/E4_hgb_S2_soft.json`) | Experiment design and configuration: İrem Güzel. Run: Mutia Maharani Kusuma. |
| E4 runs without Metropolitan Police training records (`E4C_*`) and their final test | İrem Güzel |
| E4 analyses (2024-2025 and 2026) | İrem Güzel |
| 2026 final test of the ten models in the main results table | Alviola Permatasari |

## English release

İrem Güzel prepared this English release: the English code, comments and documentation, the revised file layout, the
published result files and the release integrity checks. The study's algorithms, data splits, model settings and
recorded results were kept; [docs/validation.md](docs/validation.md) describes how the release was checked against
the original code.

İrem Güzel also prepared the research walkthrough notebook and its plotting utilities, using the published results of
the team's experiments.
