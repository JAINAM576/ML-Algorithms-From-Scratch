import numpy as np
from core.base_classifier import BaseClassifier

class LogisticRegression(BaseClassifier):
    def __init__(self, lr=0.01, n_iters=100):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Each class has its own weight vector.
        self.weights = np.zeros((n_features, n_classes))
        # One bias per class.
        self.bias = np.zeros(n_classes)

        y_onehot = np.eye(n_classes)[y]

        for _ in range(self.n_iters):
            # X = (100,4)
            # weights = (4,3)
            # linear = (100,3)
            linear = np.dot(X, self.weights) + self.bias
            probs = self._softmax(linear)

            dw = (1/n_samples) * np.dot(X.T, (probs - y_onehot))
            db = (1/n_samples) * np.sum(probs - y_onehot, axis=0)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        return self
        

    def predict(self, X):
        linear = np.dot(X, self.weights) + self.bias
        probs = self._softmax(linear)
        return np.argmax(probs, axis=1)

    def _softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)  #numerical stability trick.
        exp = np.exp(z)
        return exp / np.sum(exp, axis=1, keepdims=True)