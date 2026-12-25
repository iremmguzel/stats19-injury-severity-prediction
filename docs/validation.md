# Validation

This repository contains an English rewrite of the original study code. The rewrite changed names, comments,
messages, file layout and output schemas. It retained the study design, data splits, model parameters and
reported results.

## What has been verified

We compared the behaviour of the original and rewritten code on fixed synthetic inputs. We checked the
configurations, published results and release integrity record against archived study records. For the source
data, we compared the checksums recorded in the manifests and the original lock file. We did not reopen
the raw files or recalculate their checksums.

| Area | Check |
|---|---|
| Metrics, bootstrap, simplicity rule | same values and selections; bootstrap arrays equal |
| Calibration and soft-label weights | same calibration parameters, fit populations and two-row expansion |
| Model adapters | same 17 candidates, parameters, encodings and simplicity order |
| Logistic regression runs and selection | same selected candidate, selection table and predictions; a technical fallback run gives the same probabilities as before |
| Data join, labels, cohorts, preprocessing | same tables after mapping the renamed values and columns |
| Explainability | the permutation indices are identical after the feature groups got English names (display names are separated from the permutation order) |
| E4 analysis | same summaries, comparisons and acceptance results |
| Configs | the 24 training configs differ from the original ones only by one removed field that named the responsible team member; the config hash algorithm is unchanged |
| Scripts | the rewritten scripts produce the same outputs and figures as the original ones |
| Final-test path | the original access-controlled path and the path of this repository give byte-identical predictions, the same metrics and the same E4 summary on the same synthetic models |
| Recorded results | every number in the CSV and JSON files of `results/` is present, exactly, in the original record it was copied from; one-to-one tables have the same number of rows; all 17 E1 runs are present and match the 17 E1 configs; all JSON files are standard JSON |
| Release integrity record | generated from the original lock file, run manifests and data records, then checked against this repository: the 12 final-test configs (release config hash, bit-identical frozen threshold, model SHA-256 equal to the lock and the final-test manifest), the 6 E4 calibration parameter sets (bit-identical to the original E4 run record, not to its rounded summary), the 4 E4 development arms (experiment id, mode, config, model and prediction SHA-256), the recorded checksums for 15 development files, 3 provisional 2026 files and the data guide, the development counts, and the hashes of the 22 code files of the 2026 setup and the final-test checks; the 24 training configs equal the original ones apart from the removed field |

Some of these comparisons were also repeated in a second environment with scikit-learn 1.8.0. The pinned version of
this repository remains scikit-learn 1.9.1, the version of the recorded runs.

**Intended behaviour changes**<br>
For invalid inputs the rewritten code is stricter than the original. The logistic
regression summary checks every run-log record against its manifest; candidate selection reads predictions only from
its own output folder and checks their identifiers and hashes; a run table with a different header is refused instead
of being appended to; invalid entries of the code map are refused. The valid synthetic examples gave the same results. The
team-approval gates of the original study were removed; the data-hash checks before training and the integrity
records described below remain.

## What has not been verified yet

- **Real data:** The 2021-2025 pipeline of this code has not yet been run on the real files and compared value by value
  with the tables of the original study, and the recorded models have not been re-scored with this code. Until then,
  equivalence holds for the synthetic scope above.
- **2026:** The final test is not run again. The 2026 metrics in `results/` are copied from the original records; they
  have not been recomputed from predictions.
- **SHAP and PDP/ICE:** Their results are not included.

## Test status

A clean checkout needs no study data to run `python -m pytest -q tests`. Before the optional comparison
was updated, the full suite passed **547 tests with 1 skipped** on both Windows 11 (Python 3.12.10) and
Linux (Python 3.12.16), using scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.5. Both runs skipped the
comparison because the development files were absent.

- `tests/test_build_test_table_2026.py::test_equivalence_on_2024_val_rows` runs when all five outputs
  from [the development build](reproduction.md#1-development-tables-2021-2025) are available. They are
  `base_table.parquet`, `labels.parquet`, `code_map.csv`, `analytic_table_dev.parquet` and `feature_manifest.json`.
  The test checks the local analytic table against its manifest, then compares the row identifiers and all
  35 features for 2024 validation rows across the two table builders. It reads no real 2026 observations.
  The updated comparison was checked with synthetic files. The real-data comparison remains open.
- `tests/test_build_test_labels_2026.py::test_release_record_matches_label_code` compares the 2026 label code with the
  release integrity record; a missing record or a changed file is a failure, not a skip.
- The original code passed its own suite with 266 tests passed and 1 skipped (the same equivalence test). The rewrite
  has more tests, mainly for the integrity records and the stricter input checks.

## Release integrity and reproduction records

The original study fixed its models, thresholds and code hashes in a lock file before the 2026 data were opened, and
logged each test access. That lock is a historical record of the study and is not part of this repository. A
reproduction run uses two records instead:

- **B, the release integrity record** (`integrity/release_integrity.json`). It lists the release config hashes, the
  frozen decision thresholds, the E4 calibration parameters, the SHA-256 of the original model files and of the
  development predictions of the E4 arms, the SHA-256 of the raw data files, the hashes of the code that builds the
  2026 test table, the recorded development counts and the 2026 bootstrap constants. The files derived during setup
  have no recorded hash in B (`computed_in_reproduction`); their hashes are recorded in D. Setup and final-test runs
  stop with an error if B is missing or does not match the code and configs of the repository.
- **D, the reproduction record** (`<run_root>/reproduction_record.json`). The setup flow writes it in a new run root:
  for each derivation step the producer code, the input and output files and their SHA-256 values. It is sealed once
  setup has finished and is checked again before every final-test or E4 2026 run.

Limits of these records:

- D is a **local consistency record**. It shows that the files of one run root belong together and were not changed
  after setup. It cannot prove the authenticity of a chain that was changed consistently, files and record together.
- Only the original models can be evaluated in final-test mode. A model that is missing or whose SHA-256 differs from B
  stops that model's run; there is no mode for retrained models. The original model files and development predictions
  are not distributed, and no download location is given; B gives only their expected file names and SHA-256 values.
- Final-test outputs of a reproduction are kept apart from the recorded final test of the study.

## Numerical and version notes

- **scikit-learn 1.9.1** is pinned. The logistic regression convergence record recognises scikit-learn's internal
  switch from the `newton-cholesky` solver to `lbfgs` from the text of its warning in this version; with another
  version the detection can be lost silently. In the recorded logistic regression runs `newton-cholesky` was used and
  no technical fallback was needed.
- **Random forest** uses `n_jobs=-1`. Two runs of the same code can differ by up to 2.2e-16 in predicted probability,
  because tree outputs are summed in parallel; with `n_jobs=1` they are identical. Tests compare with a tolerance of
  1e-12.
- **HGB** is always built with `early_stopping=False`, so scikit-learn's default (`"auto"`) does not apply.
- **Dummy** ignores the sampling setting and class weights. Its calibration slope is undefined (constant predictions):
  the files in `results/` write it as `null` in JSON and leave the cell empty in CSV, while the JSON files written by
  new runs (run manifests, summaries) record it as the non-standard token `NaN`.
- **Config hash**: a config with a `technical_fallback` entry, even `null`, has a different hash from one without it.
- The recorded runs ran on more than one machine (Python 3.12 and 3.13 with the pinned packages); each run manifest
  records its versions.

## Recorded results

The files in `results/` were derived programmatically from the aggregate records of the original study: values were
copied, names and keys were translated, explanatory texts come from the constants of this code, and figures were
redrawn with its plotting code. Row-level predictions, trained models, raw data and the 2026 test inputs were not
opened for this. The original records, which are not in English, and the detailed mappings between original and
released names, schemas and config hashes are kept outside this repository.
