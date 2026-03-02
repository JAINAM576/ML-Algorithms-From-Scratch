from core.base_classifier import BaseClassifier

import numpy as np
from collections import Counter
from neighbors.distances import euclidean_distance, manhattan_distance, minkowski_distance

class KNNClassifier(BaseClassifier):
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
        k_labels = self.y_train[k_indices]

        # # Majority vote

        #  it can only work with integer labels    
        
        # predictions = np.array([
        #     np.bincount(labels).argmax()
        #     for labels in k_labels
        # ])

        predictions = np.array([
            Counter(labels).most_common(1)[0][0]
            for labels in k_labels
        ])

        return predictions
