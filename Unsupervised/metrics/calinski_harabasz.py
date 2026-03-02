# TODO: Implement Calinski-Harabasz Index from scratch
# from utils.helpers import _validate_cluster_inputs

import numpy as np
from utils.helpers import _validate_cluster_inputs


def calinski_harabasz_score(X, labels):
    X, labels = _validate_cluster_inputs(X, labels)

    n_samples, n_features = X.shape
    unique_labels = np.unique(labels)
    k = len(unique_labels)

    if k < 2:
        raise ValueError("Calinski-Harabasz requires at least 2 clusters.")

    global_mean = np.mean(X, axis=0)

    W = 0.0  # within-cluster scatter
    B = 0.0  # between-cluster scatter

    for label in unique_labels:
        cluster_points = X[labels == label]
        n_c = cluster_points.shape[0]

        if n_c == 0:
            continue

        cluster_mean = np.mean(cluster_points, axis=0)

        for point in cluster_points:
            W += np.sum((point - cluster_mean) ** 2)

        B += n_c * np.sum((cluster_mean - global_mean) ** 2)

    ch_score = (B / (k - 1)) / (W / (n_samples - k))

    return ch_score