import numpy as np
from abc import ABC, abstractmethod
import inspect


class BaseEstimator(ABC):

    def __init__(self, random_state=None):
        self.random_state = random_state

    def _validate_input(self, X):
        """Validate input data X (no y for unsupervised)."""
        if X is None:
            raise ValueError("X cannot be None")
        try:
            X = np.asarray(X)
            return X
        except Exception as e:
            raise ValueError("X must be an array")

    @abstractmethod
    def fit(self, X):
        
        pass

    @abstractmethod
    def predict(self, X):
       
        pass

    def _set_random_seed(self):
    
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
