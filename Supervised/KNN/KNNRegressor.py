from core.base_regressor import BaseRegressor
import numpy as np
from neighbors.distances import euclidean_distance, manhattan_distance, minkowski_distance

class KNNRegressor(BaseRegressor):
     def __init__(self, n_neighbors=5,metric='euclidean',p=2):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.p=p

     def fit(self, X, y):
        X, y = self._validate_input(X, y)

        self.X_train = X
        self.y_train = y
        return self

     def predict(self, X):
        X = np.asarray(X)
        if self.metric == 'euclidean':
            distances = euclidean_distance(X, self.X_train)
        elif self.metric == 'manhattan':
            distances = manhattan_distance(X, self.X_train)
        elif self.metric=="minkowski":
            distances = minkowski_distance(X, self.X_train,p=self.p)
        else:
            raise ValueError("Invalid metric")
            
        k_indices = np.argsort(distances, axis=1)[:, :self.n_neighbors]
        k_values = self.y_train[k_indices]

        return np.mean(k_values, axis=1)
