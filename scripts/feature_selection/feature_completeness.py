"""Complete-case shares for the proposed final feature list (training 2021-2023 only).
Usage: python -m scripts.feature_selection.feature_completeness <base_table.parquet> <code_map.csv> <output.json>"""
import sys, json
import pandas as pd

from src.data.preprocessing import load_unknown_codes

EXC = ["vehicle_manoeuvre", "skidding_and_overturning", "hit_object_in_carriageway", "vehicle_leaving_carriageway",
       "hit_object_off_carriageway", "journey_purpose_of_driver", "special_conditions_at_site"]
ALL = ["speed_limit", "road_type", "first_road_class", "junction_detail", "junction_control", "second_road_class", "pedestrian_crossing",
       "light_conditions", "weather_conditions", "road_surface_conditions", "special_conditions_at_site", "carriageway_hazards",
       "urban_or_rural_area", "number_of_vehicles", "day_of_week", "hour", "trunk_road_flag", "vehicle_type", "towing_and_articulation",
       "vehicle_manoeuvre", "junction_location", "skidding_and_overturning", "hit_object_in_carriageway", "vehicle_leaving_carriageway",
       "hit_object_off_carriageway", "first_point_of_impact", "journey_purpose_of_driver", "sex_of_driver", "age_of_driver",
       "engine_capacity_cc", "propulsion_code", "age_of_vehicle", "driver_imd_decile", "casualty_class", "sex_of_casualty",
       "age_of_casualty", "casualty_type", "pedestrian_location", "pedestrian_movement", "car_passenger", "bus_or_coach_passenger",
       "casualty_imd_decile"]   # the pilot's 42 candidates


def complete_case_report(b, UNK):
    """Complete-case shares of the final list with and without age_of_vehicle, raw and with the structural fix."""
    F = [f for f in ALL if f not in EXC]
    X = b[F].apply(pd.to_numeric, errors="coerce")
    M = pd.DataFrame({f: X[f].isna() | (X[f] == -1) | X[f].isin(UNK.get(f, [])) for f in F})
    raw = M.copy()
    M.loc[(X.junction_detail == 0) & (X.junction_control == -1), "junction_control"] = False
    M.loc[X.vehicle_type.isin([1, 16, 18, 22, 23, 33]), "engine_capacity_cc"] = False
    M.loc[X.vehicle_type.isin([1, 16]), "propulsion_code"] = False
    cc = lambda m, cols: round(100 * float((~m[cols].any(axis=1)).mean()), 2)
    F34 = [f for f in F if f != "age_of_vehicle"]
    return {"final_list_n": len(F), "final_list": F,
            "complete_case_%": {"35_with_age_of_vehicle": {"raw": cc(raw, F), "structural_fix": cc(M, F)},
                                "34_without_age_of_vehicle": {"raw": cc(raw, F34), "structural_fix": cc(M, F34)}}}


def main(argv=None):
    base_p, code_map_p, out_p = (sys.argv[1:] if argv is None else argv)[:3]
    b = pd.read_parquet(base_p)
    b = b[b.year <= 2023].copy()
    b["hour"] = pd.to_numeric(b.time.str[:2], errors="coerce")
    r = complete_case_report(b, load_unknown_codes(code_map_p))
    json.dump(r, open(out_p, "w"), indent=2)
    print(json.dumps(r["complete_case_%"], indent=1), r["final_list_n"])


if __name__ == "__main__":
    main()
