"""Audit of the IBRS flag against the official DfT adoption table, and validity of the severity adjustment
probabilities. No model training; raw data is only read.

Usage (from the project root):
    python -m src.labels.ibrs_flag_audit
Raw files: the same layout as src/data/join_stats19_tables.py (2021-2024 in data/raw/stats19/2021-2024/,
2025 in data/raw/stats19/).
Outputs: runs/ibrs_flag_audit/
    flag_by_force_month.csv        police force x month: casualties and share of flagged rows
    flag_vs_official_by_force.csv  per force: official adoption month and first month with a flag share >= 0.5
    adjusted_validity_by_year.csv  validity of the adjustment probabilities by year x flag x fatal
    cohort_counts_by_year.csv      cohort counts per year

Official table: DfT "Guide to severity adjustments for reported road casualties GB", Table 2 (to end 2025),
page updated 30.07.2026. The guide calls the dates "indicative".
"""
from pathlib import Path
import pandas as pd

from ..data.join_stats19_tables import dev_path

RAW = Path("data/raw/stats19")
OUT = Path("runs/ibrs_flag_audit")
YEARS = range(2021, 2026)
# Forces whose flag-0 rows are always discordant; the rule was derived from 2021-2023 only
FIXED_DISCORDANT_FORCES = (34, 44)

# police_force code -> (name, system, official adoption month YYYY-MM or None)
OFFICIAL = {
    45: ("Surrey", "CRASH", "2012-11"), 14: ("South Yorkshire", "CRASH", "2013-01"),
    21: ("Staffordshire", "CRASH", "2015-05"), 20: ("West Midlands", "CRASH", "2015-11"),
    23: ("Warwickshire", "CRASH", "2015-11"), 42: ("Essex", "CRASH", "2015-11"),
    48: ("City of London", "CRASH", "2015-11"), 53: ("Gloucestershire", "CRASH", "2015-11"),
    1: ("Metropolitan Police", "COPA", "2015-11"),  # the guide text says November 2016
    22: ("West Mercia", "CRASH", "2015-12"), 50: ("Devon and Cornwall", "CRASH", "2015-12"),
    3: ("Cumbria", "CRASH", "2016-01"), 16: ("Humberside", "CRASH", "2016-01"),
    46: ("Kent", "CRASH", "2016-01"), 36: ("Norfolk", "CRASH", "2016-02"),
    37: ("Suffolk", "CRASH", "2016-02"), 11: ("Durham", "CRASH", "2016-03"),
    10: ("Northumbria", "CRASH", "2016-04"), 40: ("Bedfordshire", "CRASH", "2016-04"),
    41: ("Hertfordshire", "CRASH", "2016-04"), 35: ("Cambridgeshire", "CRASH", "2016-05"),
    4: ("Lancashire", "CRASH", "2018-12"), 47: ("Sussex", "CRASH", "2019-04"),
    99: ("Police Scotland", "CRASH", "2019-06"), 6: ("Greater Manchester", "CRASH", "2021-02"),
    31: ("Nottinghamshire", "CRASH", "2021-02"), 13: ("West Yorkshire", "CRASH", "2021-04"),
    63: ("Dyfed-Powys", "CRASH", "2023-06"),  # the guide text says 2022
    33: ("Leicestershire", "Other", "2024-01"), 34: ("Northamptonshire", "Other", "2024-01"),
    7: ("Cheshire", "Other", "2024-05"), 17: ("Cleveland", "Other", "2024-08"),
    30: ("Derbyshire", "Other", "2024-11"), 52: ("Avon and Somerset", "Other", "2025-01"),
    55: ("Dorset", "Other", "2025-03"), 54: ("Wiltshire", "CRASH", "2025-05"),
    44: ("Hampshire", "Other", "2025-07"), 43: ("Thames Valley", "Other", "2025-07"),
    62: ("South Wales", "Other", "2025-12"),
    5: ("Merseyside", "none", None), 12: ("North Yorkshire", "none", None),  # North Yorkshire adopts in 2026
    32: ("Lincolnshire", "none", None), 60: ("North Wales", "none", None), 61: ("Gwent", "none", None),
}


def load():
    parts = []
    for y in YEARS:
        cas = pd.read_csv(dev_path(RAW, "casualty", y),
                          usecols=["collision_index", "casualty_severity", "casualty_injury_based",
                                   "enhanced_casualty_severity", "casualty_adjusted_severity_serious",
                                   "casualty_adjusted_severity_slight"],
                          dtype={"collision_index": str}, low_memory=False)
        col = pd.read_csv(dev_path(RAW, "collision", y),
                          usecols=["collision_index", "police_force", "date"],
                          dtype={"collision_index": str}, low_memory=False)
        d = cas.merge(col, on="collision_index", how="left", validate="many_to_one")
        d["year"] = y
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["ym"] = pd.to_datetime(d["date"], format="%d/%m/%Y").dt.to_period("M").astype(str)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()

    # 1) flag share per force x month (metadata fields only)
    fm = d.groupby(["police_force", "ym"]).agg(n=("casualty_injury_based", "size"),
                                                flag_share=("casualty_injury_based", "mean")).round(4)
    fm.to_csv(OUT / "flag_by_force_month.csv")

    # 2) official date compared with the flag
    rows = []
    for pf, g in fm.reset_index().groupby("police_force"):
        name, system, off = OFFICIAL.get(int(pf), ("UNKNOWN", "?", None))
        over = g[g.flag_share >= 0.5]
        first = over.ym.min() if len(over) else None
        if off is None:
            exp_on = pd.Series(False, index=g.index)
        else:
            exp_on = g.ym >= off
        # casualties whose observed flag disagrees with the flag expected from the official calendar
        mism = (g.n * ((g.flag_share - exp_on.astype(float)).abs())).sum()
        rows.append({"police_force": int(pf), "name": name, "system": system, "official_month": off,
                     "flag_first_month_ge50": first, "casualties_2021_2025": int(g.n.sum()),
                     "casualties_flag_disagrees_with_official": int(round(mism)),
                     "share_disagree": round(mism / g.n.sum(), 4)})
    fo = pd.DataFrame(rows).sort_values("casualties_flag_disagrees_with_official", ascending=False)
    fo.to_csv(OUT / "flag_vs_official_by_force.csv", index=False)

    # 3) validity of the adjustment probabilities
    d["fatal"] = d.casualty_severity == 1
    s, l = d.casualty_adjusted_severity_serious, d.casualty_adjusted_severity_slight
    d["adj_missing"] = s.isna() | l.isna()
    d["adj_out_of_range"] = ~d.adj_missing & ((s < 0) | (s > 1) | (l < 0) | (l > 1))
    d["adj_sum_not_1"] = ~d.adj_missing & ((s + l - 1).abs() > 1e-6)
    d["adj_binary"] = s.isin([0, 1])
    d["adj_eq_raw"] = s == (d.casualty_severity == 2).astype(float)
    d["enh_missing"] = d.enhanced_casualty_severity == -1
    av = d.groupby(["year", "casualty_injury_based", "fatal"]).agg(
        n=("fatal", "size"), adj_missing=("adj_missing", "sum"), adj_out_of_range=("adj_out_of_range", "sum"),
        adj_sum_not_1=("adj_sum_not_1", "sum"), adj_binary_share=("adj_binary", "mean"),
        adj_eq_raw_share=("adj_eq_raw", "mean"), enhanced_missing_share=("enh_missing", "mean")).round(4)
    av.to_csv(OUT / "adjusted_validity_by_year.csv")

    # 4) cohort rule: concordant if the flag and the official calendar agree at month level;
    #    flag-0 rows of forces 34/44 are discordant by the fixed-list rule
    off_month = d.police_force.map({k: v[2] for k, v in OFFICIAL.items()})
    official_on = off_month.notna() & (d.ym >= off_month.fillna("9999-99"))
    flag = d.casualty_injury_based == 1
    d["cohort"] = "discordant"
    d.loc[flag & official_on, "cohort"] = "concordant_ibrs"
    d.loc[~flag & ~official_on, "cohort"] = "concordant_non_ibrs"
    d.loc[d.police_force.isin(FIXED_DISCORDANT_FORCES) & ~flag, "cohort"] = "discordant"
    ch = d.groupby(["year", "cohort"]).size().unstack(fill_value=0)
    disc = d.cohort == "discordant"
    ch["discordant_of_which_met"] = d[disc & (d.police_force == 1)].groupby("year").size()
    ch["discordant_of_which_force_34_44"] = d[disc & d.police_force.isin(FIXED_DISCORDANT_FORCES)].groupby("year").size()
    ch = ch.fillna(0).astype(int)
    ch.to_csv(OUT / "cohort_counts_by_year.csv")
    print(ch.to_string(), "\n")

    print(fo.head(12).to_string(index=False))
    print()
    print(av.to_string())
    unknown = sorted(set(d.police_force.unique()) - set(OFFICIAL))
    print("\npolice_force codes missing from the official table:", unknown)


if __name__ == "__main__":
    main()
