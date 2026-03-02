import numpy as np


def _validate_cluster_inputs(X, labels):
    if X is None or labels is None:
        raise ValueError("X and labels cannot be None")
    if len(X) != len(labels):
        raise ValueError("X and labels must have the same length")
    if len(X) == 0:
        raise ValueError("X and labels must have at least one element")

    X = np.asarray(X)
    labels = np.asarray(labels)

    return X, labels
