# TODO: Implement Divisive (top-down) Hierarchical Clustering from scratch

import numpy as np

class DivisiveClustering:
    def __init__(self, n_clusters=2, max_iter=100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]

        clusters = {0: np.arange(n_samples)}

        next_cluster_id = 1

        while len(clusters) < self.n_clusters:
            cluster_id = self._select_cluster_to_split(X, clusters)
            indices = clusters.pop(cluster_id)
            left, right = self._bisect_kmeans(X[indices])

            clusters[cluster_id] = indices[left]
            clusters[next_cluster_id] = indices[right]

            next_cluster_id += 1

        self.labels_ = np.zeros(n_samples, dtype=int)
        for label, (_, indices) in enumerate(clusters.items()):
            self.labels_[indices] = label

        return self

    def _select_cluster_to_split(self, X, clusters):
        max_var = -np.inf
        selected = None

        for i, indices in clusters.items():
            if len(indices) <= 1:
                continue

            variance = np.var(X[indices])
            if variance > max_var:
                max_var = variance
                selected = i

        return selected

    def _bisect_kmeans(self, X):
        n_samples = X.shape[0]

        centroids = X[np.random.choice(n_samples, 2, replace=False)]

        for _ in range(self.max_iter):
            distances = np.linalg.norm(
                X[:, None] - centroids[None, :], axis=2
            )
            labels = np.argmin(distances, axis=1)

            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.any(labels == k)
                else centroids[k]
                for k in range(2)
            ])

            if np.allclose(centroids, new_centroids):
                break

            centroids = new_centroids

        return labels == 0, labels == 1