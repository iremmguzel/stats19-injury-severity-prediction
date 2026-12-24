"""Synthetic unit tests of the analytic table and the preprocessing factory (six required cases plus extra checks).
No real data is read. Run: python -m pytest -q tests/test_preprocessing.py"""
import os
import numpy as np, pandas as pd
import pytest

from src.data import preprocessing as P

UNK = {"junction_control": [9], "vehicle_type": [99], "sex_of_driver": [3], "urban_or_rural_area": [3]}


def raw(n=6, **over):
    d = {f: [1] * n for f in P.FEATURES if f != "hour"}
    d["time"] = ["08:15"] * n
    d.update(over)
    return pd.DataFrame(d)


# 1) -1 / empty / "unknown" -> NaN; structurally not-applicable values are NOT NaN
def test_missing_and_structural_codes():
    df = raw(5, junction_detail=[0, 0, 3, 3, 0], junction_control=[-1, 9, -1, 2, 4],
             vehicle_type=[1, 9, 22, 99, 16], engine_capacity_cc=[-1, 1600, -1, -1, -1],
             propulsion_code=[-1, 1, -1, -1, -1], time=["08:15", "", "23:59", "00:01", "12:00"])
    X = P.clean_features(df, UNK)
    assert X.junction_control.tolist()[0] == 0                       # not at a junction -> 0
    assert np.isnan(X.junction_control[1]) and np.isnan(X.junction_control[2])   # 9 unknown; -1 at a junction is truly missing
    assert X.junction_control[4] == 4                                # apparently inconsistent (roundabout) is kept
    assert X.engine_capacity_cc.tolist()[0] == 0 and X.engine_capacity_cc[2] == 0 and X.engine_capacity_cc[4] == 0
    assert np.isnan(X.engine_capacity_cc[3])                         # unknown vehicle type -> engine size truly missing
    assert X.propulsion_code[0] == 0 and X.propulsion_code[4] == 0   # pedal cycle, horse -> not applicable
    assert np.isnan(X.propulsion_code[2])                            # mobility scooter: propulsion applies, empty = missing
    assert np.isnan(X.vehicle_type[3])                               # 99 unknown
    assert X.hour.tolist()[0] == 8 and np.isnan(X.hour[1])


# 2) The rare map is learned from training rows ONLY; validation gets the same map
def test_rare_map_learned_on_train_only():
    tr = pd.DataFrame({f: [1.0] * 300 for f in P.FEATURES})
    tr.loc[:49, "vehicle_type"] = 18          # 50 training rows -> rare
    tr.loc[50:, "vehicle_type"] = 9           # 250 -> not rare
    rare = P.fit_rare_map(tr)
    assert rare["vehicle_type"] == {18: 50}
    va = pd.DataFrame({f: [1.0] * 4 for f in P.FEATURES}); va["vehicle_type"] = [18, 9, 5, np.nan]
    out = P.apply_rare_map(va, rare)
    assert out.vehicle_type.tolist()[:3] == [P.RARE_CATEGORY_CODE, 9, 5] and np.isnan(out.vehicle_type[3])


# 3) Ordinal: a category unseen in training -> NaN -> training mode under S0
def test_ordinal_unseen_goes_to_mode_S0():
    tr = pd.DataFrame({"c": [1.0, 1.0, 2.0], "n": [1.0, 2.0, 3.0]})
    pre = P.build_preprocessor("ordinal", "S0", ["c"], ["n"]).fit(tr)
    z = pre.transform(pd.DataFrame({"c": [7.0], "n": [2.0]}))
    assert z[0, 0] == pre.transform(pd.DataFrame({"c": [1.0], "n": [2.0]}))[0, 0]   # same code as the mode (1)


# 4) One-hot: unseen -> all zeros; drop=None (one column per category)
def test_onehot_unseen_all_zero_drop_none():
    tr = pd.DataFrame({"c": [1.0, 2.0, 3.0], "n": [1.0, 2.0, 3.0]})
    pre = P.build_preprocessor("onehot", "S0", ["c"], ["n"]).fit(tr)
    z = pre.transform(pd.DataFrame({"c": [9.0], "n": [1.0]}))
    assert z.shape[1] == 3 + 1 and z[0, :3].sum() == 0


# 5) Fit on training rows only: the median and mode are not affected by validation rows
def test_imputer_fitted_on_train_only():
    tr = pd.DataFrame({"c": [1.0, 1.0, 2.0], "n": [10.0, 20.0, 30.0]})
    pre = P.build_preprocessor("ordinal", "S0", ["c"], ["n"]).fit(tr)
    z = pre.transform(pd.DataFrame({"c": [np.nan], "n": [np.nan]}))
    assert z[0, 1] == 20.0                                             # training median


# 6) S1 adds indicators; S2 keeps NaN; S2 + one-hot is an error
def test_strategies_S1_S2():
    tr = pd.DataFrame({"c": [1.0, np.nan, 2.0], "n": [1.0, 2.0, np.nan]})
    s0 = P.build_preprocessor("ordinal", "S0", ["c"], ["n"]).fit(tr).transform(tr)
    s1 = P.build_preprocessor("ordinal", "S1", ["c"], ["n"]).fit(tr).transform(tr)
    s2 = P.build_preprocessor("ordinal", "S2", ["c"], ["n"]).fit(tr).transform(tr)
    assert s1.shape[1] == s0.shape[1] + 2 and not np.isnan(s0).any()
    assert np.isnan(s2).sum() == 2
    with pytest.raises(ValueError):
        P.build_preprocessor("onehot", "S2")


# Extra: no forbidden feature; label columns (including y_soft_valid) are not features
def test_no_forbidden_features():
    assert P.forbidden(P.FEATURES) == []
    assert all(c not in P.FEATURES for c in P.LABEL_COLS)
    assert P.forbidden(["y_soft_valid", "cohort", "ibrs_flag", "split"]) == ["cohort", "ibrs_flag", "split", "y_soft_valid"]


# Extra: stops unless the base table and the labels match one-to-one
def test_analytic_table_requires_one_to_one():
    base = pd.DataFrame({"row_id": ["a", "b"], "x": [1, 2]})
    lab = pd.DataFrame({"row_id": ["a"], "split": ["train"]})
    with pytest.raises(AssertionError):
        P.build_analytic_table(base, lab)


# Extra: files are opened for writing with an explicit encoding (non-ASCII text must not depend on the system code page)
def test_json_writes_are_utf8():
    import re as _re, glob
    root = os.path.join(os.path.dirname(__file__), "..")
    files = glob.glob(os.path.join(root, "src", "data", "*.py")) + [
        os.path.join(root, "src", "final_test", n) for n in ("build_base_table_2026.py", "build_test_table_2026.py")]
    for f in files:
        src = open(f, encoding="utf-8").read()
        bad = [m for m in _re.findall(r'open\([^\n]*?"w"[^\n]*?\)', src) if "encoding=" not in m]
        assert not bad, f"{os.path.basename(f)}: write without encoding {bad}"


# Extra: the local list covers every entry of the shared list (src.config) and the label-table additions
def test_forbidden_covers_shared_list_and_label_table_columns():
    shared_v1 = ["sample_weight", "w_soft", "pair_id", "casualty_severity", "police_force", "date",
                 "casualty_adjusted_severity_serious", "junction_detail_historic", "lsoa_of_driver"]
    assert P.forbidden(shared_v1) == sorted(shared_v1)
    assert P.forbidden(["y_soft_valid", "split", "ibrs_flag"]) == ["ibrs_flag", "split", "y_soft_valid"]


# Extra: the code map must use the current class names; another schema must not give an empty or partial map
def test_load_unknown_codes_rejects_other_schema(tmp_path):
    rows = [("junction_control", 1, "a", "valid"), ("junction_control", 9, "b", "unknown"),
            ("junction_control", -1, "c", "missing"), ("vehicle_type", 99, "d", "unknown"), ("vehicle_type", 97, "e", "unknown")]
    ok = tmp_path / "code_map.csv"
    pd.DataFrame(rows, columns=["feature", "code", "label", "class"]).to_csv(ok, index=False)
    assert P.load_unknown_codes(ok) == {"junction_control": [9], "vehicle_type": [97, 99]}
    old = {"valid": "gecerli", "unknown": "bilinmiyor", "missing": "eksik"}
    cases = {"old_class_names": [(f, c, l, old[k]) for f, c, l, k in rows],
             "mixed_class_names": rows[:3] + [(f, c, l, old[k]) for f, c, l, k in rows[3:]],
             "no_unknown_codes": [r for r in rows if r[3] != "unknown"]}
    for name, rs in cases.items():
        p = tmp_path / f"{name}.csv"
        pd.DataFrame(rs, columns=["feature", "code", "label", "class"]).to_csv(p, index=False)
        with pytest.raises(ValueError, match="code map"):
            P.load_unknown_codes(p)
    p = tmp_path / "no_class.csv"
    pd.DataFrame(rows, columns=["feature", "code", "label", "kind"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        P.load_unknown_codes(p)



# Extra: malformed code-map rows are rejected instead of silently dropping or truncating unknown codes
def test_load_unknown_codes_rejects_malformed_rows(tmp_path):
    rows = [("junction_control", 1, "a", "valid"), ("junction_control", 9, "b", "unknown"),
            ("junction_control", -1, "c", "missing"), ("vehicle_type", 99, "d", "unknown"), ("vehicle_type", 97, "e", "unknown")]
    expected = {"junction_control": [9], "vehicle_type": [97, 99]}

    def write(name, rs):
        p = tmp_path / f"{name}.csv"
        pd.DataFrame(rs, columns=["feature", "code", "label", "class"]).to_csv(p, index=False)
        return p

    # accepted: whole numbers written as floats, extra (pilot) features, repeated rows with the same class
    assert P.load_unknown_codes(write("float_codes", [(f, float(c), l, k) for f, c, l, k in rows])) == expected
    assert P.load_unknown_codes(write("extra_feature", rows + [("vehicle_manoeuvre", 99, "f", "unknown")])) == \
        {**expected, "vehicle_manoeuvre": [99]}
    # the repeated row stays in the list, as before the check; clean_features uses it as a set
    assert P.load_unknown_codes(write("same_class_repeat", rows + [rows[1]])) == {"junction_control": [9, 9], "vehicle_type": [97, 99]}

    bad = {"empty_feature": (rows[:1] + [("", 9, "b", "unknown")] + rows[2:], "feature names"),
           "blank_feature": (rows[:1] + [("   ", 9, "b", "unknown")] + rows[2:], "feature names"),
           "padded_feature": (rows[:1] + [(" junction_control", 9, "b", "unknown")] + rows[2:], "feature names"),
           "fractional_code": (rows[:1] + [("junction_control", 3.9, "b", "unknown")] + rows[2:], "whole numbers"),
           "text_code": (rows[:1] + [("junction_control", "x", "b", "unknown")] + rows[2:], "whole numbers"),
           "infinite_code": (rows[:1] + [("junction_control", float("inf"), "b", "unknown")] + rows[2:], "whole numbers"),
           "missing_code": (rows[:1] + [("junction_control", None, "b", "unknown")] + rows[2:], "whole numbers"),
           "conflicting_class": (rows + [("junction_control", 9, "b", "valid")], "more than one class")}
    for name, (rs, msg) in bad.items():
        with pytest.raises(ValueError, match=msg):
            P.load_unknown_codes(write(name, rs))


# Extra: the code-map builder stops on fractional numeric codes instead of truncating them; text entries are skipped
def test_build_code_map_rejects_fractional_codes(tmp_path):
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "feature_selection",
                        "code_map_and_feature_evidence.py")
    spec = importlib.util.spec_from_file_location("code_map_script", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    rows = [("t", "weather_conditions", -1, "Data missing or out of range", ""),
            ("t", "weather_conditions", 1, "Fine no high winds", ""),
            ("t", "weather_conditions", 9.0, "Unknown", ""),
            ("t", "weather_conditions", "10 to 20", "a range written as text", ""),
            ("t", "weather_conditions", "8", "Other", "")]

    def guide(name, rs):
        p = tmp_path / f"{name}.xlsx"
        with pd.ExcelWriter(p) as w:
            pd.DataFrame(rs, columns=["table", "field name", "code/format", "label", "note"]).to_excel(w, sheet_name="2024_code_list", index=False)
        return p

    km = S.build_code_map(guide("ok", rows))
    assert km[["feature", "code", "class"]].values.tolist() == [
        ["weather_conditions", -1, "missing"], ["weather_conditions", 1, "valid"],
        ["weather_conditions", 9, "unknown"], ["weather_conditions", 8, "valid"]]
    with pytest.raises(ValueError, match="not a whole number"):
        S.build_code_map(guide("fractional", rows + [("t", "weather_conditions", 3.9, "Unknown", "")]))


# Extra: changing only validation rows leaves every transformation learned from training rows unchanged
def test_validation_rows_do_not_change_learned_transformations():
    rng = np.random.default_rng(3)
    n_tr, n_va = 400, 120
    base = pd.DataFrame({f: rng.integers(1, 5, n_tr + n_va) for f in P.FEATURES if f != "hour"})
    base["time"] = ["08:15"] * (n_tr + n_va)
    base.loc[:29, "vehicle_type"] = 18                                # rare in training
    base["row_id"] = [f"r{i}" for i in range(n_tr + n_va)]
    lab = pd.DataFrame({"row_id": base.row_id, "split": ["train"] * n_tr + ["val"] * n_va, "cohort": "concordant_ibrs",
                        "ibrs_flag": 1, "y_raw": 0, "y_soft": 0.0, "y_soft_valid": True})
    base["collision_index"] = [f"c{i}" for i in range(n_tr + n_va)]
    base["vehicle_reference"] = 1
    t1, rare1 = P.make_dev_table(base, lab, {"vehicle_type": [99]})
    base2 = base.copy()
    va = base2.index >= n_tr
    base2.loc[va, "vehicle_type"] = 18                                # now frequent in validation only
    base2.loc[va, "junction_control"] = 99                            # value never seen in training
    t2, rare2 = P.make_dev_table(base2, lab, {"vehicle_type": [99]})
    assert rare1 == rare2 and rare1["vehicle_type"][18] == 30
    pd.testing.assert_frame_equal(t1[t1.split == "train"], t2[t2.split == "train"])
    assert (t2.loc[t2.split == "val", "vehicle_type"] == P.RARE_CATEGORY_CODE).all()
    for enc, strat in (("ordinal", "S0"), ("ordinal", "S1"), ("ordinal", "S2"), ("onehot", "S0"), ("onehot_scaled", "S1")):
        tr1 = t1[t1.split == "train"][P.FEATURES]
        p1 = P.build_preprocessor(enc, strat).fit(tr1)
        p2 = P.build_preprocessor(enc, strat).fit(t2[t2.split == "train"][P.FEATURES])
        np.testing.assert_array_equal(p1.transform(tr1), p2.transform(tr1))
        v1 = t1[t1.split == "val"][P.FEATURES]
        np.testing.assert_array_equal(p1.transform(v1), p2.transform(v1))
