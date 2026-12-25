"""Random forest adapter.

The tuned candidates share 200 trees, max_features="sqrt", max_samples=0.5 (each tree is grown on a
bootstrap sample of half the training rows) and no depth limit. They are ordered first by leaf size
(a larger min_samples_leaf is simpler) and then by the number of input columns (ordinal codes are
simpler than one-hot encoding). The baseline uses the scikit-learn defaults (100 trees, full-size
bootstrap samples, min_samples_leaf = 1) and is ranked as the most complex.

Trees are built in parallel (n_jobs=-1). The order in which tree outputs are summed can vary, so repeated
runs may differ by floating-point rounding (about 1e-16).
"""
from sklearn.ensemble import RandomForestClassifier
from ..config import MODEL_SEED
FAMILY = "rf"
ENCODING_DEFAULT = "ordinal"
_C = {"n_estimators": 200, "max_features": "sqrt", "max_samples": 0.5, "max_depth": None}
CANDIDATES = [
    {"id": "rf_ord_l50", "params": {**_C, "min_samples_leaf": 50}, "encoding": "ordinal", "simplicity_rank": 1, "order": 1},
    {"id": "rf_ord_l20", "params": {**_C, "min_samples_leaf": 20}, "encoding": "ordinal", "simplicity_rank": 2, "order": 2},
    {"id": "rf_oh_l20", "params": {**_C, "min_samples_leaf": 20}, "encoding": "onehot", "simplicity_rank": 3, "order": 3},
    {"id": "rf_baseline", "params": {}, "encoding": "ordinal", "simplicity_rank": 4, "order": 4},
]


def build_model(params, sampling="natural"):
    """Build an unfitted forest; random_state is always MODEL_SEED and n_jobs is -1.

    sampling == "class_weight" adds class_weight="balanced"; any other value leaves the estimator
    unchanged (undersampling is applied by the runner before fitting).
    """
    p = dict(params)
    p.update(random_state=MODEL_SEED, n_jobs=-1)
    if sampling == "class_weight":
        p["class_weight"] = "balanced"
    return RandomForestClassifier(**p)
