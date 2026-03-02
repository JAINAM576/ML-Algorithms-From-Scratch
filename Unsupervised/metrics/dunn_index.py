# TODO: Implement Dunn Index from scratch
import numpy as np
from utils.helpers import _validate_cluster_inputs

def dunn_index(X, labels):
    X, labels = _validate_cluster_inputs(X, labels)

    n_samples = X.shape[0]
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        raise ValueError("Dunn Index requires at least 2 clusters.")

    max_diameter = 0

    for label in unique_labels:
        cluster_points = X[labels == label]

        if len(cluster_points) < 2:
            continue

        for i in range(len(cluster_points)):
            for j in range(i + 1, len(cluster_points)):
                dist = np.linalg.norm(cluster_points[i] - cluster_points[j])
                if dist > max_diameter:
                    max_diameter = dist

    min_intercluster = np.inf

    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):

            cluster_i = X[labels == unique_labels[i]]
            cluster_j = X[labels == unique_labels[j]]

            for point_i in cluster_i:
                for point_j in cluster_j:
                    dist = np.linalg.norm(point_i - point_j)
                    if dist < min_intercluster:
                        min_intercluster = dist

    return min_intercluster / max_diameter


# Clusters are far apart → numerator large
# Clusters are compact → denominator small

# Dunn should be large.