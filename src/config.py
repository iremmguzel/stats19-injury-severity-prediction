"""Shared constants of the study: seeds, evaluation settings, the feature list, feature levels and forbidden columns.

These values were fixed before model selection; changing them changes the experiments.
"""
import re

MODEL_SEED = 42            # models and undersampling
EVAL_SEED = 20261128       # bootstrap, XAI sample and permutation indices
N_BOOT = 1000              # bootstrap replicates
EPS = 1e-6                 # probability clipping before the logit
N_BINS = 10                # quantile bins for reliability and ECE
XAI_N_ROWS = 20_000        # size of the XAI evaluation sample
XAI_R = 5                  # permutation repeats (3 for all models if the time budget is exceeded)

EVAL_COHORT = "concordant_ibrs"            # primary evaluation population
SPLITS_DEV = ("train", "val", "seen_2025")  # runner dev mode; 2026 only in final_test mode
SPLIT_TEST = "test_2026"

# The 35 model features (final feature list)
FEATURES = ["speed_limit", "road_type", "first_road_class", "junction_detail", "junction_control", "second_road_class",
            "pedestrian_crossing", "light_conditions", "weather_conditions", "road_surface_conditions", "carriageway_hazards",
            "urban_or_rural_area", "number_of_vehicles", "day_of_week", "hour", "trunk_road_flag", "vehicle_type",
            "towing_and_articulation", "junction_location", "first_point_of_impact", "sex_of_driver", "age_of_driver",
            "engine_capacity_cc", "propulsion_code", "age_of_vehicle", "driver_imd_decile", "casualty_class", "sex_of_casualty",
            "age_of_casualty", "casualty_type", "pedestrian_location", "pedestrian_movement", "car_passenger",
            "bus_or_coach_passenger", "casualty_imd_decile"]
NUMERIC = ["number_of_vehicles", "hour", "age_of_driver", "engine_capacity_cc", "age_of_vehicle", "age_of_casualty"]
CATEGORICAL = [f for f in FEATURES if f not in NUMERIC]

# Feature levels: 16 collision, 10 vehicle and 9 casualty features
LEVEL = {f: "collision" for f in ["speed_limit", "road_type", "first_road_class", "junction_detail", "junction_control",
                                  "second_road_class", "pedestrian_crossing", "light_conditions", "weather_conditions",
                                  "road_surface_conditions", "carriageway_hazards", "urban_or_rural_area",
                                  "number_of_vehicles", "day_of_week", "hour", "trunk_road_flag"]}
LEVEL.update({f: "vehicle" for f in ["vehicle_type", "towing_and_articulation", "junction_location", "first_point_of_impact",
                                     "sex_of_driver", "age_of_driver", "engine_capacity_cc", "propulsion_code",
                                     "age_of_vehicle", "driver_imd_decile"]})
LEVEL.update({f: "casualty" for f in ["casualty_class", "sex_of_casualty", "age_of_casualty", "casualty_type",
                                      "pedestrian_location", "pedestrian_movement", "car_passenger",
                                      "bus_or_coach_passenger", "casualty_imd_decile"]})

# Extra XAI groups: display name -> (level, members); every member of a group is at the same level
XAI_GROUPS = {
    "G-role": ("casualty", ["casualty_class", "pedestrian_location", "pedestrian_movement", "car_passenger",
                            "casualty_type"]),
    "G-vehicle": ("vehicle", ["vehicle_type", "engine_capacity_cc"]),
    "G-junction": ("collision", ["junction_detail", "junction_control", "second_road_class"]),
    "G-road": ("collision", ["speed_limit", "trunk_road_flag", "urban_or_rural_area", "first_road_class"]),
}
# Permutation order of the extra groups, kept apart from their display names. Each group or single feature gets its
# random stream from its position in the permutation order (see xai.permutation.permutation_order): the extra groups
# come first, in the order below, then the single features in alphabetical order. This reproduces the order of the
# group names used when the study's permutation indices were generated, so renaming a group never changes its
# permutation indices. Do not reorder.
XAI_GROUP_ORDER = ("G-vehicle", "G-junction", "G-role", "G-road")

# Forbidden columns: the runner stops if any of them reaches X (target, leakage, identifiers, location)
FORBIDDEN_EXACT = {"casualty_severity", "collision_severity", "y_raw", "y_soft", "cohort", "police_force",
                   "did_police_officer_attend_scene_of_accident", "number_of_casualties", "collision_index",
                   "collision_ref_no", "longitude", "latitude", "year", "date", "collision_year", "row_id",
                   "sample_weight", "w_soft", "pair_id",
                   # anything derived from y_soft, and the table's identifier and label columns
                   "y_soft_valid", "soft_invalid", "y_train", "src_pos", "split", "vehicle_reference", "ibrs_flag"}
FORBIDDEN_PATTERNS = [r".*_adjusted_severity_.*", r"^enhanced_.*severity.*", r".*_injury_based$", r".*_historic$",
                      r"^lsoa_.*", r"^location_.*", r"^local_authority_.*", r".*ibrs.*", r".*adjust.*", r".*_weight$"]


def forbidden_columns(cols):
    """Return the columns that are on the forbidden list, sorted."""
    return sorted(c for c in cols if c in FORBIDDEN_EXACT or any(re.fullmatch(p, c) for p in FORBIDDEN_PATTERNS))
