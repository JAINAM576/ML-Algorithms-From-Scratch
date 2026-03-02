import numpy as np
from core.base_regressor import BaseRegressor


class VotingRegressor(BaseRegressor):
    def __init__(self, estimators, weights=None):
        super().__init__()
        self.estimators = estimators  # list of (name, estimator)
        self.weights = weights

    def fit(self, X, y):
        X, y = self._validate_input(X, y)

        self.fitted_estimators_ = []

        for name, estimator in self.estimators:
            fitted = estimator.fit(X, y)
            self.fitted_estimators_.append((name, fitted))

        if self.weights is not None:
            if len(self.weights) != len(self.fitted_estimators_):
                raise ValueError("Number of weights must match number of estimators")

        return self

    def predict(self, X):
        if not hasattr(self, "fitted_estimators_"):
            raise ValueError("Model not fitted yet.")

        X = np.asarray(X)

        predictions = np.asarray([
            est.predict(X)
            for _, est in self.fitted_estimators_
        ])  

        if self.weights is None:
            return np.mean(predictions, axis=0)
        else:
            return np.average(predictions, axis=0, weights=self.weights)