# TODO: Implement KMeans clustering from scratch
# from core.base_clusterer import BaseClusterer

import numpy as np
from core.base_clusterer import BaseClusterer

class KMeans(BaseClusterer):
    def __init__(self, K=5, max_iters=100, plot_steps=False, tol=1e-6, init="random"):
        self.K = K
        self.max_iters = max_iters
        self.plot_steps = plot_steps
        self.tol = tol
        self.init = init
        self.clusters = [[] for _ in range(self.K)]
        self.centroids = []

    def fit(self, X):
        X = self._validate_input(X)
        self.X = X
        n_samples, n_features = X.shape
        self.n_features = n_features

        if self.init == "random":
            random_sample_indices = np.random.choice(n_samples, self.K, replace=False)
            self.centroids = [X[idx] for idx in random_sample_indices]
        elif self.init == "kmeans++":
            self.centroids = self._init_kmeans_plus_plus(X)

        for _ in range(self.max_iters):
            self.clusters = self._create_clusters(self.centroids)
            centroids_old = self.centroids
            self.centroids = self._get_centroids(self.clusters)
            if self._is_converged(centroids_old, self.centroids):
                break

        self.labels_ = np.empty(n_samples)
        for idx, cluster in enumerate(self.clusters):
            for sample_idx in cluster:
                self.labels_[sample_idx] = idx
        return self

    def _euclidean_distance(self, x1, x2):
        return np.linalg.norm(x1 - x2)

    def _create_clusters(self, centroids):
        clusters = [[] for _ in range(self.K)]
        for i, sample in enumerate(self.X):
            closest_centroid_idx = self._closest_centroid(sample, centroids)
            clusters[closest_centroid_idx].append(i)
        return clusters

    def _closest_centroid(self, sample, centroids):
        distances = [self._euclidean_distance(sample, centroid) for centroid in centroids]
        return np.argmin(distances)

    def _get_centroids(self, clusters):
        centroids = np.zeros((self.K, self.n_features))
        for i, cluster in enumerate(clusters):
            cluster_mean = np.mean(self.X[cluster], axis=0)
            centroids[i] = cluster_mean
        return centroids

    def _is_converged(self, centroids_old, centroids_new):
        shift = self._euclidean_distance(centroids_old, centroids_new)
        return shift < self.tol

    def _init_kmeans_plus_plus(self, X):
        n_samples = X.shape[0]
        centroids = []
        first_idx = np.random.choice(n_samples)
        centroids.append(X[first_idx])

        for _ in range(1, self.K):
            distances = []
            for sample in X:
                min_dist = min(self._euclidean_distance(sample, c) for c in centroids)
                distances.append(min_dist ** 2)
            distances = np.array(distances)
            probabilities = distances / distances.sum()
            next_idx = np.random.choice(n_samples, p=probabilities)
            centroids.append(X[next_idx])
        return centroids

    def predict(self, X):
        X = self._validate_input(X)
        if len(self.centroids) == 0:
            raise ValueError("Model has not been fitted yet.")
        labels = [self._closest_centroid(sample, self.centroids) for sample in X]
        return np.array(labels)