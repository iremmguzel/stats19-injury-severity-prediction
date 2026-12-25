"""Dummy baseline based on the training class distribution.

strategy="prior" predicts, for every casualty, the KSI rate of the rows it was fitted on; it learns no
relationship between the features and the target. It is reported as a reference and takes no part in
model selection.
"""
from sklearn.dummy import DummyClassifier
FAMILY = "dummy"
ENCODING_DEFAULT = "ordinal"
CANDIDATES = [{"id": "dummy_prior", "params": {"strategy": "prior"}, "simplicity_rank": 1, "order": 1}]


def build_model(params, sampling="natural"):
    """Build an unfitted DummyClassifier; sampling is accepted for a uniform interface and ignored."""
    return DummyClassifier(**params)
