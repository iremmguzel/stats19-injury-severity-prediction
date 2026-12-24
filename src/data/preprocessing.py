"""Analytic table and preprocessing factory.

Two parts:
  1) make_dev_table(): joined base table + labels -> analytic_table_dev.parquet (the runner's input table)
     - 35 features; -1, empty and "unknown" codes of the code map -> NaN; structurally not-applicable values get their
       own code (they are NOT missing)
     - the rare-category map is learned from training rows only and applied unchanged to every split
  2) build_preprocessor(encoding, strategy): the preprocessing factory passed to the runner
     - every fit happens inside the pipeline, which the runner fits on training rows only

Usage:
    python -m src.data.preprocessing <base_table.parquet> <labels.parquet> <code_map.csv> <output folder>
"""
import sys, os, json, re, hashlib, math
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

# --- The 35 model features (same order as config.FEATURES) ---
FEATURES = ["speed_limit", "road_type", "first_road_class", "junction_detail", "junction_control", "second_road_class",
            "pedestrian_crossing", "light_conditions", "weather_conditions", "road_surface_conditions", "carriageway_hazards",
            "urban_or_rural_area", "number_of_vehicles", "day_of_week", "hour", "trunk_road_flag", "vehicle_type",
            "towing_and_articulation", "junction_location", "first_point_of_impact", "sex_of_driver", "age_of_driver",
            "engine_capacity_cc", "propulsion_code", "age_of_vehicle", "driver_imd_decile", "casualty_class", "sex_of_casualty",
            "age_of_casualty", "casualty_type", "pedestrian_location", "pedestrian_movement", "car_passenger",
            "bus_or_coach_passenger", "casualty_imd_decile"]
NUMERIC = ["number_of_vehicles", "hour", "age_of_driver", "engine_capacity_cc", "age_of_vehicle", "age_of_casualty"]
CATEGORICAL = [f for f in FEATURES if f not in NUMERIC]

# --- Structurally not-applicable values ---
NO_ENGINE_CC = [1, 16, 18, 22, 23, 33]   # pedal cycle, ridden horse, tram, mobility scooter, electric motorcycle, e-scooter
NO_PROPULSION = [1, 16]                  # pedal cycle, ridden horse
NA_PROPULSION_CODE = 0                   # code unused in the data guide -> "not applicable (no engine)"
NA_ENGINE_CC = 0                         # no engine -> 0 cc
# --- Rare categories ---
RARE_MIN_TRAIN_ROWS = 100
RARE_CATEGORY_CODE = 900                 # code unused in the data guide -> "rare"

# Class values of the code map (produced by scripts/feature_selection/code_map_and_feature_evidence.py)
CODE_CLASSES = ("valid", "missing", "unknown")

LABEL_COLS = ["row_id", "collision_index", "vehicle_reference", "split", "cohort", "ibrs_flag", "y_raw", "y_soft", "y_soft_valid"]
# Forbidden columns: the single source is src.config.forbidden_columns; this module adds the label-table columns
# y_soft_valid, split and ibrs_flag. The result is the shared list plus these additions. A local copy of the shared
# list is used if src.config cannot be imported.
LABEL_TABLE_EXTRA_FORBIDDEN = {"y_soft_valid", "split", "ibrs_flag"}
FORBIDDEN_EXACT = {"casualty_severity", "collision_severity", "y_raw", "y_soft", "cohort", "police_force",
                   "did_police_officer_attend_scene_of_accident", "number_of_casualties", "collision_index",
                   "collision_ref_no", "longitude", "latitude", "year", "date", "collision_year", "row_id",
                   "sample_weight", "w_soft", "pair_id"} | LABEL_TABLE_EXTRA_FORBIDDEN
FORBIDDEN_PATTERNS = [r".*_adjusted_severity_.*", r"^enhanced_.*severity.*", r".*_injury_based$", r".*_historic$",
                      r"^lsoa_.*", r"^location_.*", r"^local_authority_.*", r".*ibrs.*", r".*adjust.*", r".*_weight$"]


try:
    from src.config import forbidden_columns as _shared_forbidden    # shared list
except ImportError:                                                    # src package not on the path
    _shared_forbidden = None


def forbidden(cols):
    local = {c for c in cols if c in FORBIDDEN_EXACT or any(re.fullmatch(p, c) for p in FORBIDDEN_PATTERNS)}
    shared = set(_shared_forbidden(cols)) if _shared_forbidden else set()
    return sorted(local | shared)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def integer_code(value):
    """Return `value` as an int if it is a finite whole number (9, 9.0, "9"); otherwise None."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not x.is_integer():
        return None
    return int(x)


def load_unknown_codes(code_map_csv):
    """Codes of class "unknown" in the code map built from the data guide, as {feature: [codes]}.

    The code map is checked before use, because a malformed map gives an empty or partial set of unknown codes and leaves
    unknown codes in the features without any error:
      - the class column holds only `CODE_CLASSES` (a map in the earlier class names is rejected) and lists at least one
        "unknown" code;
      - every feature name is non-empty and has no surrounding spaces;
      - every code is a finite whole number (9 and 9.0 are accepted; 3.9, "x", inf and empty codes are rejected rather
        than truncated or dropped);
      - a feature/code pair has a single class. Repeated rows with the same class are allowed, as the code-map builder
        writes one row per data-guide entry; they are kept as before and do not change the result.
    The map may list more features than the final feature list (the pilot candidates).
    """
    km = pd.read_csv(code_map_csv)
    missing_cols = sorted({"feature", "code", "class"} - set(km.columns))
    if missing_cols:
        raise ValueError(f"code map is missing columns {missing_cols}")
    bad = sorted(set(km["class"].astype(str)) - set(CODE_CLASSES))
    if bad:
        raise ValueError(f"code map has class values {bad}; expected only {list(CODE_CLASSES)} "
                         "(rebuild the code map with the current feature-selection script)")
    name = km["feature"].astype(str)
    bad_feature = km["feature"].isna() | (name.str.strip() == "") | (name != name.str.strip())
    if bad_feature.any():
        raise ValueError(f"code map has empty or space-padded feature names in rows {(km.index[bad_feature] + 2).tolist()} "
                         "(row numbers count the header as row 1)")
    codes = km["code"].map(integer_code)
    if codes.isna().any():
        rows = km.index[codes.isna()]
        raise ValueError(f"code map has codes that are not whole numbers: {km.loc[rows, 'code'].tolist()} "
                         f"in rows {(rows + 2).tolist()}")
    km = km.assign(code=codes.astype(int))
    n_classes = km.groupby(["feature", "code"])["class"].nunique()
    conflicts = n_classes[n_classes > 1]
    if len(conflicts):
        raise ValueError(f"code map gives more than one class to {[f'{f}={c}' for f, c in conflicts.index]}")
    if not (km["class"] == "unknown").any():
        raise ValueError("code map lists no 'unknown' codes")
    return km[km["class"] == "unknown"].groupby("feature").code.apply(lambda s: sorted(int(x) for x in s)).to_dict()


def clean_features(df, unknown):
    """Return the 35 cleaned features from the raw joined columns. Stateless rules (no fit), identical for every split.

    Order: (1) time -> hour, (2) structural masks from the RAW values, (3) -1 / empty / unknown -> NaN,
    (4) structural codes are written.
    """
    raw = df.copy()
    raw["hour"] = pd.to_numeric(raw["time"].astype(str).str[:2], errors="coerce") if "time" in raw else raw["hour"]
    X = raw[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    na_jc = (X.junction_detail == 0) & (X.junction_control == -1)
    na_eng = X.vehicle_type.isin(NO_ENGINE_CC)
    na_prop = X.vehicle_type.isin(NO_PROPULSION)
    for f in FEATURES:
        X.loc[(X[f] == -1) | X[f].isin(unknown.get(f, [])), f] = np.nan
    X.loc[na_jc, "junction_control"] = 0                     # "not at a junction" (limitation noted in the report)
    X.loc[na_eng, "engine_capacity_cc"] = NA_ENGINE_CC
    X.loc[na_prop, "propulsion_code"] = NA_PROPULSION_CODE
    return X


def fit_rare_map(X_train, min_rows=RARE_MIN_TRAIN_ROWS):
    """Valid categorical levels with fewer than min_rows training rows.

    NaN (missing or unknown) is not counted, and structural codes are frequent anyway. Returns
    {feature: {code: training rows}}.
    """
    out = {}
    for f in CATEGORICAL:
        vc = X_train[f].value_counts(dropna=True)
        r = vc[vc < min_rows]
        if len(r):
            out[f] = {int(k): int(v) for k, v in r.items()}
    return out


def apply_rare_map(X, rare_map):
    X = X.copy()
    for f, codes in rare_map.items():
        X.loc[X[f].isin(list(codes)), f] = RARE_CATEGORY_CODE
    return X


def build_analytic_table(base, labels):
    """Join the base table and the labels one-to-one on row_id (development splits only)."""
    assert labels.row_id.is_unique and base.row_id.is_unique, "row_id is not unique"
    m = base.merge(labels.drop(columns=[c for c in ("collision_index", "vehicle_reference", "casualty_reference", "year")
                                        if c in labels.columns]), on="row_id", how="inner", validate="one_to_one")
    assert len(m) == len(base) == len(labels), "base table and label rows do not match one-to-one"
    assert set(m.split.unique()) <= {"train", "val", "seen_2025"}, "unexpected split (2026 cannot be in this table)"
    return m


def make_dev_table(base, labels, unknown):
    """Return (analytic table, rare map). The rare map is learned from the training rows only."""
    m = build_analytic_table(base, labels)
    X = clean_features(m, unknown)
    rare_map = fit_rare_map(X[m.split.values == "train"])
    X = apply_rare_map(X, rare_map)
    out = pd.concat([m[LABEL_COLS].reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    assert not forbidden(FEATURES), f"forbidden column in the feature list: {forbidden(FEATURES)}"
    assert list(out.columns[len(LABEL_COLS):]) == FEATURES
    return out, rare_map


# --- 2) Preprocessing factory for the runner: factory(encoding=..., strategy=...) ---
def build_preprocessor(encoding="ordinal", strategy="S0", categorical=None, numeric=None):
    """Return the preprocessing ColumnTransformer.

    encoding: ordinal (DT, RF, HGB) | onehot (RF one-hot candidate) | onehot_scaled (LR)
    strategy: S0 = categorical mode, numeric median | S1 = S0 + missingness indicators |
              S2 = no imputation (ordinal / HGB only)
    Unseen category: ordinal -> NaN -> training mode under S0, NaN under S2; one-hot -> all zeros
    (handle_unknown='ignore', drop=None).
    """
    cat = list(CATEGORICAL if categorical is None else categorical)
    num = list(NUMERIC if numeric is None else numeric)
    if strategy not in ("S0", "S1", "S2"):
        raise ValueError(f"unknown strategy: {strategy}")
    if strategy == "S2" and encoding != "ordinal":
        raise ValueError("S2 (native NaN) is only available with integer codes, for HGB")
    ind = strategy == "S1"
    if encoding == "ordinal":
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
        cat_pipe = enc if strategy == "S2" else make_pipeline(enc, SimpleImputer(strategy="most_frequent", add_indicator=ind))
        num_pipe = "passthrough" if strategy == "S2" else SimpleImputer(strategy="median", add_indicator=ind)
    elif encoding in ("onehot", "onehot_scaled"):
        cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent", add_indicator=ind),
                                 OneHotEncoder(handle_unknown="ignore", drop=None))
        steps = [SimpleImputer(strategy="median", add_indicator=ind)]
        if encoding == "onehot_scaled":
            steps.append(StandardScaler())
        num_pipe = make_pipeline(*steps)
    else:
        raise ValueError(f"unknown encoding: {encoding}")
    return ColumnTransformer([("cat", cat_pipe, cat), ("num", num_pipe, num)], sparse_threshold=0.0)


def main(base_p, labels_p, code_map_p, out):
    os.makedirs(out, exist_ok=True)
    base = pd.read_parquet(base_p)
    labels = pd.read_parquet(labels_p)
    unknown = load_unknown_codes(code_map_p)
    t, rare_map = make_dev_table(base, labels, unknown)

    tr = t.split == "train"
    feat_stats = []
    for f in FEATURES:
        feat_stats.append({"feature": f, "type": "numeric" if f in NUMERIC else "categorical",
                           "missing_train_%": round(100 * t.loc[tr, f].isna().mean(), 2),
                           "missing_val_%": round(100 * t.loc[t.split == "val", f].isna().mean(), 2),
                           "n_levels_train": int(t.loc[tr, f].nunique()) if f in CATEGORICAL else None})
    p_out = os.path.join(out, "analytic_table_dev.parquet")
    t.to_parquet(p_out, index=False)
    manifest = {
        "input": {"base_table_sha256": sha256(base_p), "labels_sha256": sha256(labels_p), "code_map_sha256": sha256(code_map_p)},
        "output": {"file": "analytic_table_dev.parquet", "sha256": sha256(p_out), "rows": len(t),
                   "rows_by_split": t.split.value_counts().to_dict(), "columns": list(t.columns)},
        "features": FEATURES, "numeric": NUMERIC, "categorical": CATEGORICAL,
        "missing_rule": "-1, empty and the code map's 'unknown' codes -> NaN",
        "unknown_codes": {k: v for k, v in unknown.items() if k in FEATURES},
        "structural_rules": {"junction_control": "junction_detail == 0 and junction_control == -1 -> 0",
                             "engine_capacity_cc": f"vehicle_type in {NO_ENGINE_CC} -> {NA_ENGINE_CC} (not applicable)",
                             "propulsion_code": f"vehicle_type in {NO_PROPULSION} -> {NA_PROPULSION_CODE} (not applicable)"},
        "rare_level_rule": f"fewer than {RARE_MIN_TRAIN_ROWS} training rows -> {RARE_CATEGORY_CODE} ('rare'); learned from training rows only",
        "rare_map_train_counts": {f: {str(k): v for k, v in d.items()} for f, d in rare_map.items()},
        "rare_rows_train": int(sum(sum(d.values()) for d in rare_map.values())),
        "label_columns_not_features": LABEL_COLS,
        "forbidden_in_features": forbidden(FEATURES),
        "feature_stats": feat_stats,
    }
    json.dump(manifest, open(os.path.join(out, "feature_manifest.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=int)
    pd.DataFrame(feat_stats).to_csv(os.path.join(out, "feature_summary.csv"), index=False)
    print(json.dumps({k: manifest[k] for k in ("output", "rare_map_train_counts", "rare_rows_train", "forbidden_in_features")},
                     indent=1, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main(*sys.argv[1:5])
