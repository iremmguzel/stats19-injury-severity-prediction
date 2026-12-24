"""Rare category levels (training 2021-2023 only, the target is not read).
Usage: python -m scripts.feature_selection.rare_categories <base_table.parquet> <code_map.csv> <final_list.json> \
    <output.csv>"""
import sys, json
import pandas as pd

from src.data.preprocessing import load_unknown_codes

NUM = {"number_of_vehicles", "hour", "age_of_driver", "engine_capacity_cc", "age_of_vehicle", "age_of_casualty"}


def rare_levels(b, F, UNK):
    """Number of levels, rare levels and rare rows per categorical feature at thresholds 30, 100 and 500."""
    rows = []
    for f in [x for x in F if x not in NUM]:
        v = pd.to_numeric(b[f], errors="coerce")
        v = v[~(v.isna() | (v == -1) | v.isin(UNK.get(f, [])))]
        vc = v.value_counts()
        for th in (30, 100, 500):
            r = vc[vc < th]
            rows.append({"feature": f, "threshold": th, "n_levels": len(vc), "n_rare_levels": len(r),
                         "rare_rows": int(r.sum()), "rare_codes": ";".join(str(int(k)) for k in r.index)})
    return pd.DataFrame(rows)


def main(argv=None):
    base_p, code_map_p, final_list_p, out_p = (sys.argv[1:] if argv is None else argv)[:4]
    b = pd.read_parquet(base_p)
    b = b[b.year <= 2023]
    F = json.load(open(final_list_p))["final_list"]
    out = rare_levels(b, F, load_unknown_codes(code_map_p))
    out.to_csv(out_p, index=False)
    print(out[out.n_rare_levels > 0].to_string(index=False))


if __name__ == "__main__":
    main()
