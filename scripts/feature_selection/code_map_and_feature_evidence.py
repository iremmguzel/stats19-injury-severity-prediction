"""Evidence tables for the code map and the feature list (training data only).

Usage:
    python -m scripts.feature_selection.code_map_and_feature_evidence <base_table.parquet> <data_guide.xlsx> \
        <output folder>

Rules:
  - Every rule and threshold is derived from the 2021-2023 training data ONLY.
  - 2024 is read only for a feature-completeness check that does not look at the target (age_of_vehicle).
  - 2025 and 2026 are never used.

Outputs:
  code_map.csv                    feature x code x class (valid / missing / unknown), from the data guide
  structural_checks.json          structural "not applicable" checks for junction_control and the engine fields
  feature_filter_2021_23.csv      the pilot exclusion rule re-applied to 2021-2023 only
  missingness_train.csv           missingness and its relation to the target per feature of the final list (training)
  feature_selection_summary.json  summary counts
"""
import sys, os, json, re, math, numbers
import numpy as np, pandas as pd

# The pilot study's 42 candidate features (collision, vehicle and casualty level)
COL_F = ["speed_limit", "road_type", "first_road_class", "junction_detail", "junction_control", "second_road_class", "pedestrian_crossing",
         "light_conditions", "weather_conditions", "road_surface_conditions", "special_conditions_at_site", "carriageway_hazards",
         "urban_or_rural_area", "number_of_vehicles", "day_of_week", "hour", "trunk_road_flag"]
VEH_F = ["vehicle_type", "towing_and_articulation", "vehicle_manoeuvre", "junction_location", "skidding_and_overturning", "hit_object_in_carriageway",
         "vehicle_leaving_carriageway", "hit_object_off_carriageway", "first_point_of_impact", "journey_purpose_of_driver", "sex_of_driver",
         "age_of_driver", "engine_capacity_cc", "propulsion_code", "age_of_vehicle", "driver_imd_decile"]
CAS_F = ["casualty_class", "sex_of_casualty", "age_of_casualty", "casualty_type", "pedestrian_location", "pedestrian_movement", "car_passenger",
         "bus_or_coach_passenger", "casualty_imd_decile"]
FEATS = COL_F + VEH_F + CAS_F
NUMERIC = {"number_of_vehicles", "hour", "age_of_driver", "engine_capacity_cc", "age_of_vehicle", "age_of_casualty"}
UNK_PAT = re.compile(r"unknown \(self|^unknown$|^unknown or other|not known|lighting unknown|unknown vehicle type|^unallocated$", re.I)

# The pilot's hand-written list of unknown codes (for comparison only)
PILOT_UNK = {"sex_of_driver": [3], "sex_of_casualty": [9], "junction_control": [9], "light_conditions": [7], "weather_conditions": [9],
             "road_surface_conditions": [9], "first_point_of_impact": [9], "journey_purpose_of_driver": [6, 15], "vehicle_manoeuvre": [99],
             "pedestrian_location": [10], "pedestrian_movement": [9], "car_passenger": [9], "bus_or_coach_passenger": [9],
             "speed_limit": [99], "road_type": [9], "junction_detail": [99], "pedestrian_crossing": [9], "special_conditions_at_site": [9],
             "carriageway_hazards": [9], "skidding_and_overturning": [9], "hit_object_in_carriageway": [99], "vehicle_leaving_carriageway": [9],
             "hit_object_off_carriageway": [99], "towing_and_articulation": [9], "junction_location": [9], "vehicle_type": [99],
             "propulsion_code": [], "urban_or_rural_area": [3], "trunk_road_flag": [], "casualty_type": [99]}

# Structurally "not applicable":
#   junction_control: -1 -> 0 when junction_detail == 0
#   engine_capacity_cc: not applicable for vehicle types without an engine size
#   propulsion_code: not applicable only for vehicles without an engine (pedal cycle, ridden horse)
NO_ENGINE_CC = [1, 16, 18, 22, 23, 33]     # pedal cycle, horse, tram, mobility scooter, electric motorcycle, e-scooter
NO_PROPULSION = [1, 16]                    # pedal cycle, horse

# Pilot exclusion rule: within a year, missingness gap between IBRS and non-IBRS > 0.15 OR any year x system cell > 0.90
PILOT_EXCLUDED = ["special_conditions_at_site", "vehicle_manoeuvre", "skidding_and_overturning", "hit_object_in_carriageway",
                  "vehicle_leaving_carriageway", "hit_object_off_carriageway", "journey_purpose_of_driver", "age_of_vehicle"]


def guide_code(field, value):
    """Integer code of a data-guide cell, or None for a text entry that is not a code.

    Numbers must be whole (9 or 9.0); a fractional or infinite number stops the build instead of being truncated.
    Text cells keep their earlier handling: an integer string ("9") is a code, anything else (a range or a description)
    is skipped.
    """
    if isinstance(value, numbers.Number) and not isinstance(value, bool):
        if not math.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"data guide: {field} has a code that is not a whole number: {value!r}")
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_code_map(guide_path):
    """Code map from the data guide: one row per feature and code with class valid / missing / unknown."""
    g = pd.read_excel(guide_path, "2024_code_list")
    g.columns = ["table", "field", "code", "label", "note"]
    rows = []
    for f in FEATS:
        s = g[(g.field == f) & g.code.notna()]
        for c, l in zip(s.code, s.label):
            c = guide_code(f, c)
            if c is None:
                continue
            if c == -1:
                cls = "missing"
            elif UNK_PAT.search(str(l)):
                cls = "unknown"
            else:
                cls = "valid"
            rows.append({"feature": f, "code": c, "label": l, "class": cls})
    return pd.DataFrame(rows)


def main(argv=None):
    BASE, GUIDE, OUT = (sys.argv[1:] if argv is None else argv)[:3]
    os.makedirs(OUT, exist_ok=True)

    # 1) Code map from the data guide, replacing the pilot's hand-written unknown list
    km = build_code_map(GUIDE)
    km.to_csv(os.path.join(OUT, "code_map.csv"), index=False)
    UNK = km[km["class"] == "unknown"].groupby("feature").code.apply(list).to_dict()
    unk_diff = {f: {"pilot": PILOT_UNK.get(f, []), "data_guide": UNK.get(f, [])} for f in FEATS
                if sorted(PILOT_UNK.get(f, [])) != sorted(UNK.get(f, []))}

    # 2) Data: 2021-2023 (training) only, plus 2024 for feature completeness only
    b = pd.read_parquet(BASE)
    b = b[b.year <= 2024].copy()
    b["hour"] = pd.to_numeric(b.time.str[:2], errors="coerce")
    b["IBRS"] = b.casualty_injury_based.astype(int)
    X = b[FEATS].apply(pd.to_numeric, errors="coerce")
    tr = (b.year <= 2023).values

    # 3) Structurally "not applicable"
    jd0 = X.junction_detail == 0
    na_jc = jd0 & (X.junction_control == -1)
    vt = X.vehicle_type
    na_eng = vt.isin(NO_ENGINE_CC)
    na_prop = vt.isin(NO_PROPULSION)

    def miss_rate(series, mask):
        v = series[mask]
        return round(float(((v == -1) | v.isna()).mean()), 4)

    structural_checks = {
        "junction_control_minus1_and_jd0_train": int((na_jc & tr).sum()),
        "junction_control_minus1_and_jd0_share_of_jd0_train": round(float(na_jc[tr & jd0].mean()), 4),
        "jd0_but_control_1to4_train": int((jd0 & X.junction_control.between(1, 4) & tr).sum()),
        # recorded results of a separate manual review of these rows; not recomputed here
        "review_minus1_to_0_correct_share_train": 0.9976,
        "review_38599_of_which_roundabout_or_slip": 38587,
        "engine_cc_missing_by_vehicle_type_train": {int(k): miss_rate(X.engine_capacity_cc, tr & (vt == k)) for k in NO_ENGINE_CC + [9, 3, 19]},
        "propulsion_missing_by_vehicle_type_train": {int(k): miss_rate(X.propulsion_code, tr & (vt == k)) for k in NO_ENGINE_CC + [9, 3, 19]},
        "rows_engine_na_train": int((na_eng & tr).sum()), "rows_propulsion_na_train": int((na_prop & tr).sum()),
    }

    # Missing mask: -1 / empty / codes of class "unknown"; structurally not-applicable values are NOT missing
    M = pd.DataFrame(False, index=X.index, columns=FEATS)
    for f in FEATS:
        v = X[f]
        M[f] = v.isna() | (v == -1) | v.isin(UNK.get(f, []))
    M.loc[na_jc, "junction_control"] = False
    M.loc[na_eng, "engine_capacity_cc"] = False
    M.loc[na_prop, "propulsion_code"] = False

    # 4) The pilot exclusion rule, 2021-2023 ONLY
    cell = M[tr].groupby([b.year[tr], b.IBRS[tr]]).mean()
    fl = []
    for f in FEATS:
        t = cell[f].unstack()
        gap = float((t[1] - t[0]).abs().max())
        mx = float(t.max().max())
        fl.append({"feature": f, "train_missing": round(float(M.loc[tr, f].mean()), 4), "max_year_gap_IBRS_vs_non": round(gap, 4),
                   "max_cell": round(mx, 4), "excluded_2021_23": bool(gap > .15 or mx > .90), "excluded_pilot_2021_25": f in PILOT_EXCLUDED,
                   "missing_2024_feature_only": round(float(M.loc[b.year == 2024, f].mean()), 4)})
    ft = pd.DataFrame(fl)
    ft["changed"] = ft.excluded_2021_23 != ft.excluded_pilot_2021_25
    ft.to_csv(os.path.join(OUT, "feature_filter_2021_23.csv"), index=False)
    FINAL = ft.loc[~ft.excluded_2021_23, "feature"].tolist()

    # 5) Training missingness, complete-case share and relation to the target on the final list (training target only)
    ksi = (b.casualty_severity <= 2).astype(int)
    er = []
    for f in FINAL:
        m = M.loc[tr, f]
        y = ksi[tr]
        er.append({"feature": f, "train_missing_%": round(100 * m.mean(), 2),
                   "KSI_if_missing_%": round(100 * y[m].mean(), 2) if m.sum() >= 200 else None,
                   "KSI_if_observed_%": round(100 * y[~m].mean(), 2)})
    pd.DataFrame(er).sort_values("train_missing_%", ascending=False).to_csv(os.path.join(OUT, "missingness_train.csv"), index=False)

    M_old = M.copy()   # without the structural fix
    for f in FEATS:
        v = X[f]
        M_old[f] = v.isna() | (v == -1) | v.isin(UNK.get(f, []))
    summary = {
        "train_rows": int(tr.sum()),
        "candidate_features": len(FEATS), "final_features": len(FINAL), "final_feature_list": FINAL,
        "excluded_2021_23": ft.loc[ft.excluded_2021_23, "feature"].tolist(),
        "changed_vs_pilot": ft.loc[ft.changed, "feature"].tolist(),
        "complete_case_train_final_list_no_structural_fix_%": round(100 * float((~M_old.loc[tr, FINAL].any(axis=1)).mean()), 2),
        "complete_case_train_final_list_with_structural_fix_%": round(100 * float((~M.loc[tr, FINAL].any(axis=1)).mean()), 2),
        "missing_definition": "-1 / empty / codes of class 'unknown' in the data guide; structurally not-applicable values are not missing",
        "unknown_code_map_differences_pilot_vs_guide": unk_diff,
        "age_of_vehicle": {"train_missing_%": round(100 * float(M.loc[tr, "age_of_vehicle"].mean()), 2),
                           "missing_2024_%": round(100 * float(M.loc[b.year == 2024, "age_of_vehicle"].mean()), 2),
                           "train_missing_by_year_IBRS": {f"{k[0]}_{k[1]}": round(float(v), 4) for k, v in cell["age_of_vehicle"].items()}},
        "year_used_as_feature": False,
    }
    json.dump(structural_checks, open(os.path.join(OUT, "structural_checks.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(summary, open(os.path.join(OUT, "feature_selection_summary.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(structural_checks, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(ft.to_string(index=False))


if __name__ == "__main__":
    main()
