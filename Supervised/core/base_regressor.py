import numpy as np
from .base_estimator import BaseEstimator
from metrics.regression.r2_score import r2_score


class BaseRegressor(BaseEstimator):
    def score(self, X, y):
        # X, y = self._validate_input(X, y)
        y_pred = self.predict(X)
        return r2_score(y, y_pred)
