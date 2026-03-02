# TODO: Implement Agglomerative (bottom-up) Hierarchical Clustering from scratch
import numpy as np

class AgglomerativeClustering:
    def __init__(self, n_clusters=2, linkage="average"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]

        dist_matrix =self._pairwise_distances(X)
        np.fill_diagonal(dist_matrix, np.inf)

        clusters = {i: [i] for i in range(n_samples)}
        active = set(clusters.keys())

        while len(active) > self.n_clusters:
            i, j = self._find_closest(dist_matrix, active)

            clusters[i] += clusters[j]
            active.remove(j)

            self._update_distances(dist_matrix, clusters, i, j, active)

        self.labels_ = np.zeros(n_samples, dtype=int)
        for label, cluster_id in enumerate(active):
            for idx in clusters[cluster_id]:
                self.labels_[idx] = label

        return self
    

    def _pairwise_distances(self,X):
        norms = np.sum(X**2, axis=1, keepdims=True)
        distances = norms + norms.T - 2 * X @ X.T
        distances = np.maximum(distances, 0)  
        return np.sqrt(distances)
    
    def _find_closest(self, dist_matrix, active):
        min_dist = np.inf
        best_pair = None

        for i in active:
            for j in active:
                if i < j:
                    if dist_matrix[i, j] < min_dist:
                        min_dist = dist_matrix[i, j]
                        best_pair = (i, j)

        return best_pair
    def _update_distances(self, dist_matrix, clusters, i, j, active):
        for k in active:
            if k != i:
                if self.linkage == "single":
                    new_dist = min(dist_matrix[i, k], dist_matrix[j, k])

                elif self.linkage == "complete":
                    new_dist = max(dist_matrix[i, k], dist_matrix[j, k])

                elif self.linkage == "average":
                    size_i = len(clusters[i])
                    size_j = len(clusters[j])
                    size_k = len(clusters[k])

                    new_dist = (
                        (size_i - len(clusters[j])) * dist_matrix[i, k] +
                        len(clusters[j]) * dist_matrix[j, k]
                    ) / (size_i)

                else:
                    raise ValueError("Unsupported linkage")

                dist_matrix[i, k] = new_dist
                dist_matrix[k, i] = new_dist

        dist_matrix[j, :] = np.inf
        dist_matrix[:, j] = np.inf