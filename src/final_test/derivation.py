"""Setup steps S1-S10: the producers of the 13 derived files and the content checks between them.

Each step calls the study's own producer code; this module only gives it the verified input paths and the fixed output
paths of the run root (`integrity.DERIVED_FILES`). The chain is:

    S1  data guide (sheet 2024_code_list)          -> code map               (build_code_map)
    S2  15 raw 2021-2025 files                     -> development base table (join_stats19_tables.main)
    S3  development base table                     -> development labels     (target_cohort_split.main)
    S4  base table + labels + code map             -> analytic table + feature manifest (preprocessing.main)
    S5  base table + labels                        -> E4 canonical development populations (populations.main)
    S6  3 raw 2026 files                           -> 2026 base table        (build_base_table_2026.build_base_2026)
    S7  2026 base table                            -> rows with casualty_severity = -1 removed
    S8  filtered 2026 base table                   -> 2026 labels + canonical 2026 table
    S9  filtered base + labels + code map + feature manifest -> 2026 test table (training rare-category map)
    S10 canonical 2026 table                       -> collision bootstrap .npz + .npz.json

Setup reads only what these producers need: the 2026 producers read the severity, injury-based flag and adjustment
fields to label rows and the bootstrap reads collision ids, split and cohort. The checks below compare identifiers,
split, cohort, collision and reference label between files and never write a target summary, a metric or a prediction.

The development counts (P09) are compared with B after S3 and S4. For every row_id, split, cohort, collision_index and
y_raw must agree between the label table and each table derived from it, so equal counts and equal row_id sets alone
are not enough.
"""
import json
import os
from collections import namedtuple

import pandas as pd

from . import integrity as I
from ..config import EVAL_COHORT, SPLIT_TEST
from ..data import join_stats19_tables, preprocessing
from ..evaluation.bootstrap import load_bootstrap
from ..label_sensitivity import final_test as e4_final_test, populations
from ..labels import target_cohort_split
from . import build_base_table_2026, build_test_table_2026
from . import build_test_labels_2026 as labels_2026
from . import filter_invalid_severity_2026 as invalid_severity
from scripts.feature_selection.code_map_and_feature_evidence import build_code_map

# Columns that tie a row to its split, cohort, collision and reference label.
BINDING_COLUMNS = ("split", "cohort", "collision_index", "y_raw")

Context = namedtuple("Context", "run_root record_path record raw_paths raw_dev_dir raw_2026_dir produced")


def _fail(msg):
    raise I.FinalTestIntegrityError(msg)


def _path(ctx, key):
    return I.derived_path(ctx.run_root, key)


def _step_dir(ctx, key):
    return os.path.dirname(_path(ctx, key))


# --- Producers -------------------------------------------------------------------------------------------------------

def _s1_code_map(ctx):
    # Same call as the feature-selection script: the map is built from the data guide only.
    build_code_map(ctx.raw_paths[I.DATA_GUIDE_INPUT]).to_csv(_path(ctx, "code_map"), index=False)


def _s2_dev_base_table(ctx):
    join_stats19_tables.main(ctx.raw_dev_dir, _step_dir(ctx, "dev_base_table"))


def _s3_dev_labels(ctx):
    target_cohort_split.main(_path(ctx, "dev_base_table"), _step_dir(ctx, "dev_labels"))


def _s4_dev_analytic_table(ctx):
    preprocessing.main(_path(ctx, "dev_base_table"), _path(ctx, "dev_labels"), _path(ctx, "code_map"),
                         _step_dir(ctx, "dev_analytic_table"))


def _s5_dev_canonical(ctx):
    populations.main(_path(ctx, "dev_base_table"), _path(ctx, "dev_labels"),
                        _step_dir(ctx, "dev_canonical_populations"))


def _s6_test_base_table(ctx):
    paths = {t: ctx.raw_paths[f"raw_2026/dft-road-casualty-statistics-{t}-provisional-2026.csv"]
             for t in I.RAW_TABLES}
    base, q = build_base_table_2026.build_base_2026(paths)
    base.to_parquet(_path(ctx, "test_base_table"), index=False)
    with open(os.path.join(_step_dir(ctx, "test_base_table"), "quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(q, f, indent=1, ensure_ascii=False, default=int)


def _s7_filter(ctx):
    base = pd.read_parquet(_path(ctx, "test_base_table"))
    if not base["row_id"].is_unique:
        _fail("S7: row_id of the 2026 base table is not unique")
    kept, dropped = invalid_severity.filter_invalid(base)
    kept.to_parquet(_path(ctx, "test_base_table_filtered"), index=False)
    with open(os.path.join(_step_dir(ctx, "test_base_table_filtered"), "filter_report.json"), "w",
              encoding="utf-8") as f:
        json.dump({"rule": "rows with casualty_severity = -1 (severity unknown) are removed; any other invalid code "
                           "stops the setup", "rows_before": int(len(base)), "rows_removed": len(dropped),
                   "rows_after": int(len(kept))}, f, indent=1)


def _s8_test_labels(ctx):
    labels_2026.write_labels_and_canonical(_path(ctx, "test_base_table_filtered"), _path(ctx, "test_labels"),
                                           _path(ctx, "test_canonical"), ctx.record_path)


def _s9_test_table(ctx):
    manifest, _ = I.load_strict_json(_path(ctx, "dev_feature_manifest"), "development feature manifest")
    I.check_feature_manifest_link(manifest, ctx.produced)
    # The rare-category map learned on training rows comes from the feature manifest of THIS run root's analytic table.
    rare_map = build_test_table_2026.load_train_rare_map(manifest, dev_sha=ctx.produced["dev_analytic_table"])
    unknown = build_test_table_2026.load_unknown_codes(_path(ctx, "code_map"))
    table, _ = build_test_table_2026.make_test_table(pd.read_parquet(_path(ctx, "test_base_table_filtered")),
                                               pd.read_parquet(_path(ctx, "test_labels")), unknown, rare_map)
    table.to_parquet(_path(ctx, "test_table"), index=False)


def _s10_bootstrap(ctx):
    b = ctx.record.data["bootstrap_2026"]
    e4_final_test.build_bootstrap(_path(ctx, "test_canonical"), _path(ctx, "test_bootstrap_npz"), B=b["B"],
                                  seed=b["seed"])


_PRODUCERS = {"S1": _s1_code_map, "S2": _s2_dev_base_table, "S3": _s3_dev_labels, "S4": _s4_dev_analytic_table,
              "S5": _s5_dev_canonical, "S6": _s6_test_base_table, "S7": _s7_filter, "S8": _s8_test_labels,
              "S9": _s9_test_table, "S10": _s10_bootstrap}


# --- Content checks --------------------------------------------------------------------------------------------------

def check_dev_counts(table, record, what):
    """P09: rows, split and cohort counts of a development table equal the counts recorded in B."""
    c = record.data["dev_counts"]
    cells = table.groupby(["split", "cohort"]).size()
    by_cell = {s: {k: int(cells.get((s, k), 0)) for k in I.COHORTS} for s in I.DEV_SPLITS}
    by_split = {s: int((table["split"] == s).sum()) for s in I.DEV_SPLITS}
    unknown = (set(table["split"].unique()) - set(I.DEV_SPLITS)) | (set(table["cohort"].unique()) - set(I.COHORTS))
    if unknown or len(table) != c["rows"] or by_split != c["by_split"] or by_cell != c["by_split_cohort"]:
        _fail(f"P09: row, split or cohort counts of {what} differ from the counts recorded in the release integrity "
              "record")


def check_row_bindings(ref, other, columns, ref_name, other_name):
    """Same row_id set, each row_id once, and for every row_id equal values in `columns`."""
    for df, name in ((ref, ref_name), (other, other_name)):
        if df["row_id"].isna().any() or not df["row_id"].is_unique:
            _fail(f"row_id of {name} is empty or not unique")
    if set(ref["row_id"]) != set(other["row_id"]):
        _fail(f"{other_name} and {ref_name} have different row_id sets")
    m = ref[["row_id", *columns]].merge(other[["row_id", *columns]], on="row_id", suffixes=("_ref", "_other"),
                                        validate="one_to_one")
    for c in columns:
        a, b = m[f"{c}_ref"], m[f"{c}_other"]
        same = (a == b) | (a.isna() & b.isna())
        if not same.all():
            _fail(f"{int((~same).sum())} rows of {other_name} differ from {ref_name} in {c} (row-level binding)")


def _read(ctx, key, columns):
    return pd.read_parquet(_path(ctx, key), columns=list(columns))


def _check_s3(ctx):
    lab = _read(ctx, "dev_labels", ("row_id", "split", "cohort"))
    check_dev_counts(lab, ctx.record, "the development labels")


def _check_s4(ctx):
    cols = ("row_id",) + BINDING_COLUMNS
    lab, table = _read(ctx, "dev_labels", cols), _read(ctx, "dev_analytic_table", cols)
    check_row_bindings(lab, table, BINDING_COLUMNS, "dev_labels", "dev_analytic_table")
    check_dev_counts(table, ctx.record, "the development analytic table")
    manifest, _ = I.load_strict_json(_path(ctx, "dev_feature_manifest"), "development feature manifest")
    I.check_feature_manifest_link(manifest, ctx.produced)


def _check_s5(ctx):
    cols = ("row_id", "ibrs_flag") + BINDING_COLUMNS
    check_row_bindings(_read(ctx, "dev_labels", cols), _read(ctx, "dev_canonical_populations", cols),
                       BINDING_COLUMNS + ("ibrs_flag",), "dev_labels", "dev_canonical_populations")


def _check_s7(ctx):
    """The filtered table must equal the base table without its casualty_severity = -1 rows: same columns, dtypes,
    row order and values in every column (the row index is reset on both sides)."""
    base = pd.read_parquet(_path(ctx, "test_base_table"))
    kept = pd.read_parquet(_path(ctx, "test_base_table_filtered")).reset_index(drop=True)
    expected = base[base["casualty_severity"] != -1].reset_index(drop=True)
    if list(kept.columns) != list(expected.columns) or not kept.equals(expected):
        _fail("S7: the filtered 2026 table is not the base table without its casualty_severity = -1 rows")


def _check_s8(ctx):
    base = _read(ctx, "test_base_table_filtered", ("row_id", "collision_index"))
    lab = pd.read_parquet(_path(ctx, "test_labels"))
    check_row_bindings(base, lab, ("collision_index",), "test_base_table_filtered", "test_labels")
    if set(lab["split"].unique()) != {SPLIT_TEST}:
        _fail(f"S8: the 2026 labels must all have split {SPLIT_TEST}")
    canon = pd.read_parquet(_path(ctx, "test_canonical"))
    rebuilt = labels_2026.canonical_from_labels(lab)
    if list(canon.columns) != list(rebuilt.columns) or not canon.equals(rebuilt):
        _fail("S8: the canonical 2026 table is not the one rebuilt from the 2026 labels")


def _check_s9(ctx):
    cols = ("row_id", "ibrs_flag") + BINDING_COLUMNS
    lab, table = _read(ctx, "test_labels", cols), _read(ctx, "test_table", cols)
    check_row_bindings(lab, table, BINDING_COLUMNS + ("ibrs_flag",), "test_labels", "test_table")
    canon = _read(ctx, "test_canonical", cols)
    check_row_bindings(lab, canon, BINDING_COLUMNS + ("ibrs_flag",), "test_labels", "test_canonical")


def _check_s10(ctx):
    canon = _read(ctx, "test_canonical", ("collision_index", "split", "cohort"))
    ids = canon.loc[canon["cohort"] == EVAL_COHORT, "collision_index"].astype(str).to_numpy()
    k = len(set(ids))
    I.check_bootstrap_pair(_path(ctx, "test_bootstrap_npz"), _path(ctx, "test_bootstrap_meta"), ctx.record,
                           ctx.produced["test_canonical"], k=k)
    # Full loader check: B and seed of the study, every evaluation collision mapped and none left over.
    try:
        load_bootstrap(_path(ctx, "test_bootstrap_npz"), ids, production=True)
    except ValueError as e:
        _fail(f"S10: the 2026 bootstrap does not fit the canonical concordant_ibrs collisions: {e}")


_CHECKS = {"S3": _check_s3, "S4": _check_s4, "S5": _check_s5, "S7": _check_s7, "S8": _check_s8, "S9": _check_s9,
           "S10": _check_s10}


# --- One step ----------------------------------------------------------------------------------------------------------

def run_step(spec, ctx, code_root):
    """Verify the inputs and the producer code of one step, run it, hash and check its outputs.

    Raw inputs are re-hashed against B, derived inputs against the outputs of the earlier steps (a missing or changed
    input stops the step). Outputs recorded in B must have exactly the recorded hash. Returns the step entry of D.
    """
    inputs = {}
    for key in spec.inputs:
        if key in I.RAW_INPUTS:
            inputs.update(I.verify_raw_inputs(ctx.record, ctx.raw_paths, (key,)))
            continue
        if key not in ctx.produced:
            _fail(f"{spec.name}: input {key} has not been produced by an earlier step")
        p = _path(ctx, key)
        if not os.path.isfile(p):
            _fail(f"{spec.name}: input {key} is missing ({p})")
        if I.sha256_file(p) != ctx.produced[key]:
            _fail(f"{spec.name}: input {key} changed after step {I.DERIVED_FILES[key][0]}")
        inputs[key] = ctx.produced[key]
    I.verify_code(ctx.record, code_root, spec.producers)
    os.makedirs(_step_dir(ctx, spec.outputs[0]))
    _PRODUCERS[spec.name](ctx)
    outputs = {}
    for key in spec.outputs:
        p = _path(ctx, key)
        if not os.path.isfile(p):
            _fail(f"{spec.name}: the producer did not write {key}")
        sha = I.sha256_file(p)
        recorded = ctx.record.recorded_sha256(key)
        if recorded is not None and sha != recorded:
            _fail(f"{spec.name}: {key} has SHA-256 {sha}, the release integrity record has {recorded}; the recorded "
                  "value is authoritative")
        outputs[key] = sha
    ctx.produced.update(outputs)
    check = _CHECKS.get(spec.name)
    if check is not None:
        check(ctx)
    return {"step": spec.name, "producers": {p: ctx.record.data["code_sha256"][p] for p in spec.producers},
            "inputs": inputs, "outputs": outputs}
