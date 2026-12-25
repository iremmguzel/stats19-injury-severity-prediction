"""Synthetic tests of the grouped, level-aware permutation importance."""
import numpy as np, pandas as pd, pytest
from src.config import FEATURES, XAI_GROUP_ORDER, XAI_GROUPS
from src.xai import permutation as px
from src.data.preprocessing import build_preprocessor
from src.models import FAMILIES


@pytest.fixture(scope="module")
def fitted(table):
    tr = table[table.split == "train"]
    ev = table[(table.split == "val") & (table.cohort == "concordant_ibrs")].reset_index(drop=True)
    pre = build_preprocessor("ordinal", "S0").fit(tr[FEATURES])
    m = FAMILIES["hgb"].build_model({"max_iter": 100}).fit(pre.transform(tr[FEATURES]), tr.y_raw)
    return tr, ev, (lambda X: m.predict_proba(pre.transform(X))[:, 1])


def test_indices_reproducible_and_bound_to_sample(tmp_path, fitted):
    _, ev, _ = fitted
    g = px.define_groups(FEATURES)
    a, meta = px.make_perm_indices(ev, g, R=2)
    b, _ = px.make_perm_indices(ev, g, R=2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    px.save_perm_indices(a, meta, tmp_path / "perm.npz")
    c, _ = px.load_perm_indices(tmp_path / "perm.npz", ev)
    assert all(np.array_equal(a[k], c[k]) for k in a)
    with pytest.raises(ValueError):
        px.load_perm_indices(tmp_path / "perm.npz", ev.iloc[::-1])
    assert {"G-role", "G-vehicle", "G-junction", "G-road"} <= set(g)


def test_level_consistency_and_only_group_columns_change(fitted):
    _, ev, _ = fitted
    g = px.define_groups(FEATURES)
    u = px.unit_ids(ev)
    idx, _ = px.make_perm_indices(ev, g, R=1)
    lvl, cols = g["G-road"]
    Xp = px.apply_perm(ev[FEATURES], cols, u[lvl], idx["G-road__r0"])
    assert Xp.assign(c=ev.collision_index.values).groupby("c")[cols].nunique().max().max() == 1     # consistent within a collision
    others = [f for f in FEATURES if f not in cols]
    assert Xp[others].equals(ev[FEATURES][others])
    lvl, cols = g["G-vehicle"]
    Xa = px.apply_perm(ev[FEATURES], cols, u[lvl], idx["G-vehicle__r0"])
    veh = ev.collision_index.astype(str) + "|" + ev.vehicle_reference.astype(str)
    assert Xa.assign(v=veh.values).groupby("v")[cols].nunique().max().max() == 1                   # consistent within a vehicle


def test_known_structure_recovered_and_R3(fitted):
    _, ev, pp = fitted
    g = px.define_groups(FEATURES)
    idx, meta = px.make_perm_indices(ev, g, R=5)
    raw, summ = px.grouped_importance(pp, ev, FEATURES, ev.y_raw.to_numpy(), idx, meta)
    top = list(summ[~summ.group.str.startswith("G-")].group.head(4))
    assert {"vehicle_type", "speed_limit", "casualty_class"} & set(top)
    noise = summ.set_index("group").loc[["sex_of_driver", "weather_conditions"], "mean_loss"]
    assert (noise.abs() < 0.02).all()
    raw3, _ = px.grouped_importance(pp, ev, FEATURES, ev.y_raw.to_numpy(), idx, meta, R=3)
    assert raw3.repeat.max() == 2 and np.allclose(raw3.loss, raw[raw.repeat < 3].loss)               # same first three repeats


def test_train_support_violations(fitted):
    tr, ev, _ = fitted
    g = px.define_groups(FEATURES)
    u = px.unit_ids(ev)
    idx, _ = px.make_perm_indices(ev, g, R=1)
    Xs = px.apply_perm(ev[FEATURES], ["pedestrian_location"], u["casualty"], idx["pedestrian_location__r0"])
    Xg = px.apply_perm(ev[FEATURES], g["G-role"][1], u["casualty"], idx["G-role__r0"])
    vs = px.train_support_violations(tr, Xs, [("casualty_class", "pedestrian_location")]).unseen_share[0]
    vg = px.train_support_violations(tr, Xg, [("casualty_class", "pedestrian_location")]).unseen_share[0]
    assert vs > 0.05 and vg == 0.0


def test_permutation_order_is_separate_from_display_names():
    """Extra groups come first in XAI_GROUP_ORDER, then single features alphabetically; a partial feature set keeps the
    relative order of the groups it contains, so each group's seed index is its position among the present groups."""
    assert set(XAI_GROUP_ORDER) == set(XAI_GROUPS)
    full = px.permutation_order(px.define_groups(FEATURES))
    assert full[:4] == list(XAI_GROUP_ORDER) and full[4:] == sorted(FEATURES)
    partial = [f for f in FEATURES if f != "engine_capacity_cc"]        # drops G-vehicle
    order = px.permutation_order(px.define_groups(partial))
    assert order[:3] == ["G-junction", "G-role", "G-road"] and order[3:] == sorted(partial)
