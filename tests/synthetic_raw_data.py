"""Synthetic raw STATS19 files for the setup tests. No real data is used.

`write_raw_files` writes the 15 development CSV files (2021-2025), the three provisional 2026 files and a data guide
workbook with the sheet `2024_code_list`, in the layout the producers read. Every value is drawn from a seeded generator.

Cohorts are built from the labelling rule itself: rows of police force 45 (official injury-based adoption in 2012) with
the injury-based flag are `concordant_ibrs`; rows of force 5 (no official adoption) are `concordant_non_ibrs` without
the flag and `discordant` with it. In `concordant_ibrs` the adjusted probability equals the raw label, so `y_soft ==
y_raw` there. A chosen number of training rows outside that cohort get a fractional probability (the two-row expansion
of the soft-label arm).
"""
import os

import numpy as np
import pandas as pd

from scripts.feature_selection.code_map_and_feature_evidence import CAS_F, COL_F, NUMERIC, VEH_F

COHORT_FORCE_FLAG = {"concordant_ibrs": (45, 1), "concordant_non_ibrs": (5, 0), "discordant": (5, 1)}
UNKNOWN_CODE = 9
VALID_CODES = (1, 2, 3, 4)
SEVERITY_P = (0.02, 0.2, 0.78)            # fatal, serious, slight


def write_data_guide(path):
    """Data guide workbook: every candidate feature has -1 (missing), valid codes 1-4 and code 9 'Unknown'."""
    rows = []
    for table, feats in (("collision", COL_F), ("vehicle", VEH_F), ("casualty", CAS_F)):
        for f in feats:
            rows.append((table, f, -1, "Data missing or out of range", None))
            if f in NUMERIC:
                continue
            rows += [(table, f, c, f"value {c}", None) for c in VALID_CODES]
            rows.append((table, f, UNKNOWN_CODE, "Unknown (self reported)", None))
    pd.DataFrame(rows, columns=["table", "field form", "code/format", "label", "note"]).to_excel(
        path, sheet_name="2024_code_list", index=False)


def _feature_values(rng, feats, n):
    out = {}
    for f in feats:
        if f == "hour":
            continue
        if f in NUMERIC:
            v = rng.integers(1, 90, n)
        else:
            v = rng.choice(np.array(VALID_CODES + (UNKNOWN_CODE, -1)), n, p=[0.3, 0.3, 0.2, 0.14, 0.03, 0.03])
        out[f] = v
    return out


def _year_tables(rng, year, cohort_counts, months, two_row, invalid_severity=0):
    """Collision, vehicle and casualty tables of one year. cohort_counts: {cohort: casualties}. Every collision has one
    vehicle and one or two casualties of the same cohort."""
    cols, vehs, cass = [], [], []
    start = 0
    for cohort, n in cohort_counts.items():
        if n == 0:
            continue
        force, flag = COHORT_FORCE_FLAG[cohort]
        n_coll = (n + 1) // 2
        sizes = np.full(n_coll, 2)
        if n % 2:
            sizes[-1] = 1
        ids = np.array([f"{year}{force:02d}{start + i:07d}" for i in range(n_coll)])
        start += n_coll
        month = rng.choice(months, n_coll)
        day = rng.integers(1, 29, n_coll)
        col = pd.DataFrame({"collision_index": ids, "collision_year": year,
                            "collision_ref_no": [f"0{x[-7:]}" for x in ids], "police_force": force,
                            "collision_severity": rng.integers(1, 4, n_coll),
                            "date": [f"{d:02d}/{m:02d}/{year}" for d, m in zip(day, month)],
                            "time": [f"{h:02d}:{mm:02d}" for h, mm in zip(rng.integers(0, 24, n_coll),
                                                                         rng.integers(0, 60, n_coll))],
                            "collision_injury_based": flag})
        col = col.assign(**_feature_values(rng, [f for f in COL_F if f != "hour"], n_coll))
        veh = pd.DataFrame({"collision_index": ids, "collision_year": year,
                            "collision_ref_no": col["collision_ref_no"], "vehicle_reference": 1})
        veh = veh.assign(**_feature_values(rng, VEH_F, n_coll))
        veh["vehicle_type"] = rng.choice([1, 2, 3, 9, 11, 19, -1], n_coll)
        cas_ids = np.repeat(ids, sizes)
        cas = pd.DataFrame({"collision_index": cas_ids, "collision_year": year,
                            "collision_ref_no": np.repeat(col["collision_ref_no"].to_numpy(), sizes),
                            "vehicle_reference": 1,
                            "casualty_reference": np.concatenate([np.arange(1, s + 1) for s in sizes])})
        sev = rng.choice([1, 2, 3], n, p=SEVERITY_P)
        serious = np.where(sev <= 2, 1.0, 0.0)
        cas["casualty_severity"] = sev
        cas["casualty_adjusted_severity_serious"] = serious
        cas["casualty_injury_based"] = flag
        cas = cas.assign(**_feature_values(rng, CAS_F, n))
        cols.append(col), vehs.append(veh), cass.append(cas.assign(_cohort=cohort))
    col, veh, cas = (pd.concat(x, ignore_index=True) for x in (cols, vehs, cass))
    # fractional probabilities outside concordant_ibrs (non-fatal rows)
    eligible = np.flatnonzero((cas["_cohort"] != "concordant_ibrs").to_numpy() & (cas["casualty_severity"] != 1).to_numpy())
    if two_row > len(eligible):
        raise ValueError("not enough rows outside concordant_ibrs for the fractional probabilities")
    pick = rng.choice(eligible, two_row, replace=False)
    cas.loc[pick, "casualty_adjusted_severity_serious"] = np.round(rng.uniform(0.05, 0.95, two_row), 6)
    cas["casualty_adjusted_severity_slight"] = 1.0 - cas["casualty_adjusted_severity_serious"]
    cas["enhanced_casualty_severity"] = cas["casualty_severity"]
    if invalid_severity:
        bad = rng.choice(len(cas), invalid_severity, replace=False)
        cas.loc[bad, "casualty_severity"] = -1
    return col, veh, cas.drop(columns="_cohort")


def split_two_row(total, years, weights):
    """Spread `total` fractional rows over the training years in proportion to `weights` (exact sum)."""
    w = np.asarray(weights, float)
    parts = np.floor(total * w / w.sum()).astype(int)
    parts[0] += total - parts.sum()
    return dict(zip(years, parts.tolist()))


def write_raw_files(root, cohorts_by_year, two_row_train, cohorts_2026, invalid_2026=5, outside_h1_2026=20, seed=7):
    """Write the synthetic raw files under `root` and return (data guide path, dev folder, 2026 folder).

    cohorts_by_year: {year: (concordant_ibrs, concordant_non_ibrs, discordant)} for 2021-2025;
    two_row_train: training rows (2021-2023) with a fractional adjusted probability;
    cohorts_2026: the same triple for January-June 2026; `invalid_2026` of those rows get casualty_severity = -1 and
    `outside_h1_2026` extra casualties fall in July 2026 (removed by the date filter).
    """
    rng = np.random.default_rng(seed)
    dev, test = os.path.join(root, "raw_dev"), os.path.join(root, "raw_2026")
    os.makedirs(os.path.join(dev, "2021-2024"), exist_ok=True)
    os.makedirs(test, exist_ok=True)
    guide = os.path.join(root, "data_guide.xlsx")
    write_data_guide(guide)
    names = ("concordant_ibrs", "concordant_non_ibrs", "discordant")
    train_years = [y for y in sorted(cohorts_by_year) if y <= 2023]
    shares = split_two_row(two_row_train, train_years, [sum(cohorts_by_year[y][1:]) for y in train_years])
    for year, counts in sorted(cohorts_by_year.items()):
        frac = shares.get(year, min(50, (counts[1] + counts[2]) // 2) if year > 2023 else 0)
        tables = _year_tables(rng, year, dict(zip(names, counts)), np.arange(1, 13), frac)
        sub = "2021-2024" if year < 2025 else ""
        for t, df in zip(("collision", "vehicle", "casualty"), tables):
            df.to_csv(os.path.join(dev, sub, f"dft-road-casualty-statistics-{t}-{year}.csv"), index=False)
    h1 = _year_tables(rng, 2026, dict(zip(names, cohorts_2026)), np.arange(1, 7), 20, invalid_severity=invalid_2026)
    july = _year_tables(rng, 2026, {"concordant_ibrs": outside_h1_2026}, np.array([7]), 0)
    # July collisions get their own collision ids
    july = [df.assign(collision_index="9" + df["collision_index"]) for df in july]
    for t, a, b in zip(("collision", "vehicle", "casualty"), h1, july):
        pd.concat([a, b], ignore_index=True).to_csv(
            os.path.join(test, f"dft-road-casualty-statistics-{t}-provisional-2026.csv"), index=False)
    return guide, dev, test
