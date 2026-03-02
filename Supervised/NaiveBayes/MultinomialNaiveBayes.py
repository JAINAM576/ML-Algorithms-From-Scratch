from core.base_classifier import BaseClassifier
import numpy as np




class MultinomialNB(BaseClassifier):

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if np.any(X < 0):
            raise ValueError("Features must be non-negative for MultinomialNB")

        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape

        self.class_count_ = {}
        self.feature_count_ = {}

        for c in self.classes_:
            X_c = X[y == c]
            self.class_count_[c] = len(X_c)
            self.feature_count_[c] = np.sum(X_c, axis=0)

        self.class_log_prior_ = {}
        for c in self.classes_:
            prior = self.class_count_[c] / n_samples
            self.class_log_prior_[c] = np.log(prior)

        self.feature_log_prob_ = {}

        for c in self.classes_:
            smoothed_counts = self.feature_count_[c] + self.alpha
            total_count = np.sum(smoothed_counts)
            probs = smoothed_counts / total_count
            self.feature_log_prob_[c] = np.log(probs)
        return self

    def predict(self, X):
        X = np.array(X)
        predictions = []

        for x in X:
            class_scores = {}

            for c in self.classes_:
                log_prob = self.class_log_prior_[c]
                for j in range(len(x)):
                    log_prob += x[j] * self.feature_log_prob_[c][j]
                class_scores[c] = log_prob

            predicted_class = max(class_scores, key=class_scores.get)
            predictions.append(predicted_class)

        return np.array(predictions)
