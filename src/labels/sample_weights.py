"""Weighted two-row expansion of soft labels for the SOFT arm of the label experiment (E4).

A training record i with soft target 0 < s_i < 1 becomes two rows: (x_i, y = 1, w = s_i) followed by
(x_i, y = 0, w = 1 - s_i). A record with s_i in {0, 1} stays a single row with weight 1; rows with zero
weight are never created. With these weights the weighted log-loss of the expanded rows equals the
soft-label cross-entropy of the original records.

Checked after every expansion: weights sum to 1 per record, the total weight is n, sum(w * y) = sum(s),
the number of rows is n + #{0 < s < 1}, and all rows of a record share one collision.

expand_two_row never sees the features. The caller fits preprocessing on the original training rows
and then builds the expanded matrix by indexing, X_expanded = X_transformed[src_pos], so preprocessing
parameters are learned from the original records, not from duplicated rows. Callers expand training
rows only; predictions and evaluation use the original rows. sample_weight is on the forbidden-feature
list in src/config.py, so it cannot be used as a feature.
"""
import numpy as np
import pandas as pd


def expand_two_row(row_id, collision_index, y_soft):
    """Expand training records into weighted rows (see the module docstring).

    Returns a DataFrame with columns src_pos (position of the record in the input), row_id,
    collision_index, y_train (int8) and sample_weight (float). Records keep their input order; the two rows
    of an expanded record are adjacent, with y = 1 first.
    Raises ValueError if the inputs differ in length, row_id is not unique, or y_soft contains NaN or
    values outside [0, 1].
    """
    rid = pd.Series(np.asarray(row_id))
    cid = pd.Series(np.asarray(collision_index))
    s = np.asarray(y_soft, dtype=float)
    n = len(s)
    if not (len(rid) == len(cid) == n):
        raise ValueError("row_id, collision_index and y_soft have different lengths")
    if not rid.is_unique:
        raise ValueError("row_id values are not unique")
    if np.isnan(s).any():
        raise ValueError("y_soft contains NaN: records with an invalid soft probability must be removed "
                         "before expansion")
    if ((s < 0) | (s > 1)).any():
        raise ValueError("y_soft contains values outside [0, 1]")
    frac = (s > 0) & (s < 1)
    # Keep the input order; the two rows of an expanded record are adjacent, y = 1 first.
    reps = np.where(frac, 2, 1)
    src = np.repeat(np.arange(n), reps)
    first = np.ones(len(src), dtype=bool)
    first[1:] = src[1:] != src[:-1]
    s_src = s[src]
    y = np.where(frac[src], first.astype(int), s_src.astype(int))
    w = np.where(frac[src], np.where(first, s_src, 1 - s_src), 1.0)
    out = pd.DataFrame({"src_pos": src, "row_id": rid.to_numpy()[src], "collision_index": cid.to_numpy()[src],
                        "y_train": y.astype("int8"), "sample_weight": w})
    _postconditions(out, s)
    return out


def _postconditions(out, s):
    n = len(s)
    assert (out.sample_weight > 0).all(), "zero or negative weight produced"
    assert out.src_pos.between(0, n - 1).all()
    per = out.groupby("src_pos").sample_weight.sum()
    assert len(per) == n and np.allclose(per.to_numpy(), 1.0, atol=1e-12, rtol=0)
    assert abs(out.sample_weight.sum() - n) <= 1e-9 * max(n, 1)
    assert abs((out.sample_weight * out.y_train).sum() - s.sum()) <= 1e-9 * max(n, 1)
    assert len(out) == n + int(((s > 0) & (s < 1)).sum())
    assert out.groupby("src_pos").collision_index.nunique().eq(1).all()


def fit_soft(pre, model, X_train, y_soft, row_id, collision_index):
    """Train the SOFT arm in the required order.

    Preprocessing is fitted on the original training rows, the records are then expanded to two rows,
    and the model is fitted with the expansion weights. E4 trains without class weights, resampling or
    early stopping, so a model with class_weight set or early_stopping enabled is rejected.
    Returns (pre, model, expanded).
    """
    if getattr(model, "class_weight", None) not in (None,):
        raise ValueError("class_weight is not used in the label experiment (E4)")
    if getattr(model, "early_stopping", False) not in (False,):
        raise ValueError("early_stopping must be False in the label experiment (E4)")
    Xt = pre.fit_transform(X_train)
    exp = expand_two_row(row_id, collision_index, y_soft)
    idx = exp.src_pos.to_numpy()
    model.fit(Xt[idx], exp.y_train.to_numpy(), sample_weight=exp.sample_weight.to_numpy())
    return pre, model, exp
