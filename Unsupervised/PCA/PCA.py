# TODO: Implement PCA (Principal Component Analysis) from scratch
# from core.base_transformer import BaseTransformer
import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        n_features = X.shape[1]
        if self.n_components is None:
            n_components = n_features
        else:
            n_components = int(self.n_components)
            if n_components < 1 or n_components > n_features:
                raise ValueError("n_components must be between 1 and number of features.")

        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        cov_matrix = np.cov(X_centered, rowvar=False)
        # Eigen decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        idxs = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idxs]
        eigenvalues = eigenvalues[idxs]

        total_variance = np.sum(eigenvalues)
        if total_variance <= 0:
            raise ValueError("Total variance is zero; PCA cannot be computed.")

        self.explained_variance_ = eigenvalues
        self.explained_variance_ratio_ = eigenvalues / total_variance

        self.components_ = eigenvectors[:, :n_components]
        return self

    def transform(self, X):
        if self.components_ is None or self.mean_ is None:
            raise ValueError("PCA is not fitted. Call fit() before transform().")

        X_centered = X - self.mean_
        return np.dot(X_centered, self.components_)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
