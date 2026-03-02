# TODO: Implement Silhouette Score from scratch

import numpy as np
from utils.helpers import _validate_cluster_inputs

def silhouette_score(X, labels):
    X = np.array(X)
    labels = np.array(labels)

    n_samples = len(X)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        raise ValueError("Silhouette score requires at least 2 clusters.")

    silhouette_values = []

    # Loop over every point
    for i in range(n_samples):

        current_point = X[i]
        current_label = labels[i]

        same_cluster_distances = []
        other_cluster_distances = {}

        for j in range(n_samples):
            if i == j:
                continue  

            distance = np.linalg.norm(current_point - X[j])

            if labels[j] == current_label:
                same_cluster_distances.append(distance)
            else:
                if labels[j] not in other_cluster_distances:
                    other_cluster_distances[labels[j]] = []
                other_cluster_distances[labels[j]].append(distance)

        if len(same_cluster_distances) == 0:
            silhouette_values.append(0)
            continue

        a = np.mean(same_cluster_distances)

        b = np.inf
        for cluster_label in other_cluster_distances:
            mean_distance = np.mean(other_cluster_distances[cluster_label])
            if mean_distance < b:
                b = mean_distance

        s = (b - a) / max(a, b)
        silhouette_values.append(s)

    return np.mean(silhouette_values)