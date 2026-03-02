import numpy as np
from DecisionTree.DecisionTreeRegressor import DecisionTreeRegressor
from core.base_regressor import BaseRegressor

class RandomForestRegressor(BaseRegressor):
    def __init__(self, n_trees=10, max_depth=10, min_sample_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_sample_split = min_sample_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.trees = []

        for _ in range(self.n_trees):
            tree = DecisionTreeRegressor(
                min_sample_split=self.min_sample_split,
                max_depth=self.max_depth,
                n_features=self.n_features
            )

            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        return self
        

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def predict(self, X):
        # Shape: (n_trees, n_samples)
        predictions = np.array([tree.predict(X) for tree in self.trees])
        # Now take mean across trees
        return np.nanmean(predictions, axis=0)