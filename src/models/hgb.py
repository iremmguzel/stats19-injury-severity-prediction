"""Histogram gradient boosting adapter.

Candidates are ordered first by tree size (fewer leaves per tree is simpler) and then by
learning_rate * max_iter (a smaller total boosting step is simpler):
max_leaf_nodes 15 with learning_rate 0.05, then 0.1 (max_iter 300); max_leaf_nodes 31 with the
scikit-learn defaults (learning_rate 0.1, max_iter 100), then learning_rate 0.05 with max_iter 300.

Settings shared by every candidate:
- early_stopping=False, so each model is trained for exactly max_iter iterations on all rows passed to fit.
  This must be set explicitly: scikit-learn's default ("auto") enables early stopping on large data
  and holds out part of the training rows as an internal validation set.
- categorical_features=None, so ordinal category codes are split as numeric values.
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from ..config import MODEL_SEED
FAMILY = "hgb"
ENCODING_DEFAULT = "ordinal"
CANDIDATES = [
    {"id": "hgb_lr005_l15", "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "max_iter": 300}, "simplicity_rank": 1, "order": 1},
    {"id": "hgb_lr01_l15", "params": {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 300}, "simplicity_rank": 2, "order": 2},
    {"id": "hgb_baseline", "params": {}, "simplicity_rank": 3, "order": 3},      # scikit-learn defaults: learning_rate 0.1, max_leaf_nodes 31, max_iter 100
    {"id": "hgb_lr005_l31", "params": {"learning_rate": 0.05, "max_leaf_nodes": 31, "max_iter": 300}, "simplicity_rank": 4, "order": 4},
]


def build_model(params, sampling="natural"):
    """Build an unfitted model; random_state is always MODEL_SEED.

    Raises ValueError if params ask for early stopping. sampling == "class_weight" adds
    class_weight="balanced"; any other value leaves the estimator unchanged (undersampling is applied
    by the runner before fitting).
    """
    p = dict(params)
    if p.get("early_stopping", False) is not False:
        raise ValueError("HGB early_stopping must be False")
    p.update(early_stopping=False, random_state=MODEL_SEED, categorical_features=None)
    if sampling == "class_weight":
        p["class_weight"] = "balanced"
    return HistGradientBoostingClassifier(**p)
