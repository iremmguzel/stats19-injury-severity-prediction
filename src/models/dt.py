"""Decision tree adapter.

Gini criterion on ordinal category codes. The tuned candidates fix min_samples_leaf = 50 and are ordered
by depth limit, from shallowest to unlimited: max_depth 8, 12, then None. The baseline uses the
scikit-learn defaults (no depth limit, min_samples_leaf = 1) and is ranked as the most complex.
No class weights are used unless sampling == "class_weight".
"""
from sklearn.tree import DecisionTreeClassifier
from ..config import MODEL_SEED
FAMILY = "dt"
ENCODING_DEFAULT = "ordinal"
CANDIDATES = [
    {"id": "dt_d8_l50", "params": {"max_depth": 8, "min_samples_leaf": 50}, "simplicity_rank": 1, "order": 1},
    {"id": "dt_d12_l50", "params": {"max_depth": 12, "min_samples_leaf": 50}, "simplicity_rank": 2, "order": 2},
    {"id": "dt_dNone_l50", "params": {"max_depth": None, "min_samples_leaf": 50}, "simplicity_rank": 3, "order": 3},
    {"id": "dt_baseline", "params": {}, "simplicity_rank": 4, "order": 4},
]


def build_model(params, sampling="natural"):
    """Build an unfitted tree; random_state is always MODEL_SEED.

    sampling == "class_weight" adds class_weight="balanced"; any other value leaves the estimator
    unchanged (undersampling is applied by the runner before fitting).
    """
    p = {"criterion": "gini", **params, "random_state": MODEL_SEED}
    if sampling == "class_weight":
        p["class_weight"] = "balanced"
    return DecisionTreeClassifier(**p)
