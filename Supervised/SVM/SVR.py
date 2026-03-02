import numpy as np
from core.base_regressor import BaseRegressor
class SVR(BaseRegressor):
    def __init__(self, learning_rate=0.01, lambda_param=0.01, n_iters=1000, epsilon=0.1):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.epsilon = epsilon
        self.w = None
        self.b = None

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for i, x_i in enumerate(X):
                y_pred = np.dot(x_i, self.w) + self.b
                if abs(y[i] - y_pred) < self.epsilon:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    sign = np.sign(y_pred - y[i])
                    self.w -= self.lr * (2 * self.lambda_param * self.w + sign * x_i)
                    self.b -= self.lr * sign
        return self

    def predict(self, X):
        return np.dot(X, self.w) + self.b