"""Synthetic STATS19-like hierarchical table (collision > vehicle > casualty). No real data is used."""
import sys, os
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.config import FEATURES, LEVEL  # noqa: E402

CODES = {"speed_limit": [20, 30, 40, 50, 60, 70], "road_type": [1, 2, 3, 6, 7], "first_road_class": [1, 2, 3, 4, 5, 6],
         "junction_detail": [0, 13, 16, 17, 18, 19], "junction_control": [0, 1, 2, 3, 4], "second_road_class": [0, 1, 3, 6],
         "pedestrian_crossing": [0, 1, 4, 5, 8], "light_conditions": [1, 4, 5, 6], "weather_conditions": [1, 2, 3, 8],
         "road_surface_conditions": [1, 2, 3, 4], "carriageway_hazards": [0, 2, 11, 99], "urban_or_rural_area": [1, 2],
         "day_of_week": list(range(1, 8)), "trunk_road_flag": [1, 2], "vehicle_type": [1, 2, 3, 9, 11, 19],
         "towing_and_articulation": [0, 1, 5], "junction_location": [0, 1, 2, 5, 8], "first_point_of_impact": [0, 1, 2, 3, 4],
         "sex_of_driver": [1, 2], "propulsion_code": [1, 2, 3, 8], "driver_imd_decile": list(range(1, 11)),
         "casualty_class": [1, 2, 3], "sex_of_casualty": [1, 2], "casualty_type": [0, 1, 2, 9, 11], "pedestrian_location": [0, 1, 5, 9],
         "pedestrian_movement": [0, 1, 3, 9], "car_passenger": [0, 1, 2], "bus_or_coach_passenger": [0, 1, 4],
         "casualty_imd_decile": list(range(1, 11))}


def make_table(n_coll=2500, seed=0, split_years=(("train", 0.6), ("val", 0.3), ("seen_2025", 0.1))):
    rng = np.random.default_rng(seed)
    col = pd.DataFrame({"collision_index": [f"C{seed}_{i}" for i in range(n_coll)]})
    col["split"] = rng.choice([s for s, _ in split_years], n_coll, p=[q for _, q in split_years])
    col["cohort"] = rng.choice(["concordant_ibrs", "concordant_non_ibrs", "discordant"], n_coll, p=[.6, .25, .15])
    for f in [f for f in FEATURES if LEVEL[f] == "collision"]:
        col[f] = rng.choice(CODES[f], n_coll) if f in CODES else (rng.integers(0, 24, n_coll) if f == "hour" else rng.integers(1, 4, n_coll))
    veh = col.loc[col.index.repeat(rng.integers(1, 3, n_coll))].reset_index(drop=True)
    veh["vehicle_reference"] = veh.groupby("collision_index").cumcount() + 1
    for f in [f for f in FEATURES if LEVEL[f] == "vehicle"]:
        veh[f] = rng.choice(CODES[f], len(veh)) if f in CODES else rng.integers(17, 90, len(veh)).astype(float)
    veh["engine_capacity_cc"] = rng.choice([0, 125, 1200, 1600, 2000], len(veh)).astype(float)
    cas = veh.loc[veh.index.repeat(rng.integers(1, 3, len(veh)))].reset_index(drop=True)
    for f in [f for f in FEATURES if LEVEL[f] == "casualty"]:
        cas[f] = rng.choice(CODES[f], len(cas)) if f in CODES else rng.integers(1, 95, len(cas)).astype(float)
    cas.loc[cas.casualty_class != 3, ["pedestrian_location", "pedestrian_movement"]] = 0
    cas["row_id"] = np.arange(len(cas))
    z = (-2.0 + 0.03 * (cas.speed_limit - 30) + 1.0 * cas.vehicle_type.isin([1, 2]) + 0.7 * (cas.casualty_class == 3)
         + 0.02 * (cas.age_of_casualty - 40) + 0.4 * (cas.light_conditions >= 4))
    cas["y_raw"] = (rng.random(len(cas)) < 1 / (1 + np.exp(-z))).astype(int)
    frac = rng.random(len(cas)) < 0.25                              # fractional y_soft, like the DfT adjustment probability
    cas["y_soft"] = np.where(frac, np.where(cas.y_raw == 1, rng.uniform(0.6, 0.99, len(cas)), rng.uniform(0.01, 0.3, len(cas))),
                             cas.y_raw.astype(float))
    cas["y_soft_valid"] = True
    for f in ["age_of_driver", "driver_imd_decile", "junction_location"]:          # missing values (NaN after the code map)
        cas.loc[rng.random(len(cas)) < 0.1, f] = np.nan
    return cas


@pytest.fixture(scope="session")
def table():
    return make_table()


@pytest.fixture
def table_csv(tmp_path, table):
    p = tmp_path / "analytic_table_dev.csv"
    table.to_csv(p, index=False)
    return p
