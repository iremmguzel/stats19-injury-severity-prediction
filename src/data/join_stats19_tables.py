"""Data inventory and STATS19 table join.

Development table (2021-2025):
    python -m src.data.join_stats19_tables <STATS19 folder> <output folder> [reference data_manifest.csv]

Outputs:
    data_manifest.csv          table, year, rows, columns, size and SHA-256 of every CSV
    base_table.parquet         one row = one casualty, with its collision and vehicle columns; RAW values
    join_quality_report.json   join checks

Rules:
  - Every check is an assert: if one fails, the code stops and writes NO output.
  - The table stays raw. The code map, structural fixes, feature selection and missing-value handling come later
    (preprocessing.py).
  - Target and metadata columns are kept for labelling; they never enter the model. split, cohort and y_raw are added
    by the labelling step.
  - 2026 is not read here. The 2026 table is built only for the final evaluation, with
    src/final_test/build_base_table_2026.py.
"""
import sys, os, json, hashlib
import pandas as pd

TABLES = ["collision", "vehicle", "casualty"]
DEV_YEARS = list(range(2021, 2026))
# Identifier columns are read as text (e.g. collision_ref_no "010552583" keeps its leading 0)
STR_COLS = {"collision_index": str, "collision_ref_no": str, "lsoa_of_casualty": str,
            "lsoa_of_driver": str, "lsoa_of_accident_location": str}
KC = ["collision_index"]
KV = ["collision_index", "vehicle_reference"]
KS = ["collision_index", "vehicle_reference", "casualty_reference"]
# Metadata and label columns needed for the target and the cohort (they never enter the model)
META = ["row_id", "collision_index", "vehicle_reference", "casualty_reference", "year", "police_force", "date",
        "casualty_severity", "casualty_adjusted_severity_serious", "casualty_adjusted_severity_slight",
        "casualty_injury_based", "enhanced_casualty_severity", "collision_severity", "collision_injury_based"]


def sha256(p):
    """SHA-256 of a file, used to confirm that the same source file is used."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(p):
    return pd.read_csv(p, low_memory=False, dtype=STR_COLS)


def join_and_check(col, veh, cas, years):
    """Join the three tables and run every acceptance check as an assert.

    Returns (base, q). A failed check raises AssertionError (the caller writes no output).
    """
    q = {"rows_input": {"collision": len(col), "vehicle": len(veh), "casualty": len(cas)}}

    # 1) Key checks (BEFORE the join)
    for t, df, keys in (("collision", col, KC), ("vehicle", veh, KV), ("casualty", cas, KS)):
        k = df[keys].astype(str)
        assert not (k.isin(["", "nan", "None"]) | k.eq("-1")).any().any(), f"{t}: empty or -1 key"
        assert df.collision_year.astype(int).isin(years).all(), f"{t}: unexpected year"
    q["duplicate_keys"] = {"collision": int(col.duplicated(KC).sum()),
                           "vehicle": int(veh.duplicated(KV).sum()),
                           "casualty": int(cas.duplicated(KS).sum())}
    q["orphans"] = {"vehicle_without_collision": int((~veh.collision_index.isin(col.collision_index)).sum()),
                    "casualty_without_collision": int((~cas.collision_index.isin(col.collision_index)).sum()),
                    "casualty_without_vehicle": int(len(cas) - cas.merge(veh[KV], on=KV).shape[0])}
    assert all(v == 0 for v in q["duplicate_keys"].values()), f"duplicate key: {q['duplicate_keys']}"
    assert all(v == 0 for v in q["orphans"].values()), f"orphan record: {q['orphans']}"

    # 2) Join: the base table is the casualty table (the unit of observation is the casualty)
    #    casualty <- collision: collision_index;  casualty <- vehicle: collision_index + vehicle_reference
    #    validate="many_to_one": a repeated key in the right table raises an error, so rows cannot multiply
    col_keep = [c for c in col.columns if c not in ("collision_year", "collision_ref_no")]
    veh_keep = [c for c in veh.columns if c not in ("collision_year", "collision_ref_no")]
    # Non-key columns with the same name (e.g. escooter_flag in both the casualty and the vehicle table) get the table
    # name as a suffix, so pandas never creates ambiguous _x/_y names.
    col_part = col[col_keep].rename(columns={c: f"{c}_collision" for c in set(col_keep) & set(cas.columns) - set(KC)})
    veh_part = veh[veh_keep].rename(
        columns={c: f"{c}_vehicle" for c in set(veh_keep) & (set(cas.columns) | set(col_part.columns)) - set(KV)})
    base = (cas.merge(col_part, on=KC, how="left", validate="many_to_one")
               .merge(veh_part, on=KV, how="left", validate="many_to_one"))
    assert not any(c.endswith(("_x", "_y")) for c in base.columns), "ambiguous column name (_x/_y)"
    base.insert(0, "row_id", base.collision_index + "_" + base.vehicle_reference.astype(str)
                + "_" + base.casualty_reference.astype(str))
    base = base.rename(columns={"collision_year": "year"})

    # 3) Checks AFTER the join
    q["rows_output"] = len(base)
    q["rows_equal_casualties"] = len(base) == len(cas)
    q["row_id_unique"] = bool(base.row_id.is_unique)
    q["rows_per_year"] = {int(k): int(v) for k, v in base.year.astype(int).value_counts().sort_index().items()}
    q["n_columns_output"] = base.shape[1]
    q["meta_columns_present"] = {m: m in base.columns for m in META}
    assert q["rows_equal_casualties"], "output rows differ from the number of casualties"
    assert q["row_id_unique"], "row_id is not unique"
    assert all(q["meta_columns_present"].values()), "a metadata column needed for labelling is missing"
    return base, q


def dev_path(src, table, year):
    """Path of a development CSV: 2021-2024 files are in the '2021-2024' subfolder, 2025 in the main folder."""
    sub = "2021-2024" if year < 2025 else ""
    return os.path.join(src, sub, f"dft-road-casualty-statistics-{table}-{year}.csv")


def main(src, out, ref_manifest=None):
    os.makedirs(out, exist_ok=True)
    frames, manifest = {t: [] for t in TABLES}, []
    for t in TABLES:
        for y in DEV_YEARS:
            p = dev_path(src, t, y)
            df = read_table(p)
            frames[t].append(df)
            manifest.append({"table": t, "year": y, "file": os.path.relpath(p, src), "rows": len(df),
                             "columns": df.shape[1], "size_bytes": os.path.getsize(p), "sha256": sha256(p)})
    schema_same = {t: all(list(f.columns) == list(frames[t][-1].columns) for f in frames[t]) for t in TABLES}
    assert all(schema_same.values()), f"schema differs between years: {schema_same}"
    if ref_manifest:   # compare SHA-256 values with a reference manifest
        ref = pd.read_csv(ref_manifest).set_index("file").sha256
        now = pd.DataFrame(manifest).set_index("file").sha256
        assert ref.reindex(now.index).eq(now).all(), "manifest hash does not match"

    col, veh, cas = (pd.concat(frames[t], ignore_index=True) for t in TABLES)
    base, q = join_and_check(col, veh, cas, DEV_YEARS)
    q["schema_same_all_years"] = schema_same
    if ref_manifest:
        q["manifest_hash_check"] = "ok"

    # Written only after every check has passed
    pd.DataFrame(manifest).to_csv(os.path.join(out, "data_manifest.csv"), index=False)
    base.to_parquet(os.path.join(out, "base_table.parquet"), index=False)
    json.dump(q, open(os.path.join(out, "join_quality_report.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(q, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
