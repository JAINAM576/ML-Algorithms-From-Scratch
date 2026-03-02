import numpy as np
from .base_estimator import BaseEstimator


class BaseTransformer(BaseEstimator):

    def predict(self, X):
        return self.transform(X)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def transform(self, X):
        raise NotImplementedError(
            "This transformer does not implement transform()."
        )
