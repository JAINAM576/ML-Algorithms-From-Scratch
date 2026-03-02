import numpy as np
from abc import ABC, abstractmethod
import inspect


class BaseEstimator(ABC):

    def __init__(self, random_state=None):
        self.random_state = random_state

    def _validate_input(self, X, y):
        if X is None or y is None:
            raise ValueError("X and y cannot be None")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        try:
            X = np.asarray(X)
            y = np.asarray(y)
            return X, y
        except Exception as e:
            raise ValueError("X and y must be arrays")

    @abstractmethod
    def fit(self, X, y):
        """
        Fit model to data.
        Must return self.
        """
        pass

    @abstractmethod
    def predict(self, X):
        """
        Predict using fitted model.
        """
        pass


    def _set_random_seed(self):
        """
        Set random seed if provided.
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)


    def get_params(self):
        params = {}
        signature = inspect.signature(self.__init__)
        for name in signature.parameters:
            if name != "self":
                params[name] = getattr(self, name, None)
        return params

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
