import numpy as np
from .base_estimator import BaseEstimator
from metrics.classification.accuracy import accuracy


class BaseClassifier(BaseEstimator):
    def score(self, X, y):
        X, y = self._validate_input(X, y)
        y_pred = self.predict(X)
        return accuracy(y, y_pred)

    def predict_proba(self, X):
        raise NotImplementedError(
            "This classifier does not implement predict_proba()."
        )
