import numpy as np
from .base_estimator import BaseEstimator
from metrics.silhouette_score import silhouette_score


class BaseClusterer(BaseEstimator):

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def score(self, X):
        labels = self.predict(X)
        return silhouette_score(X, labels)