import numpy as np
from core.base_classifier import BaseClassifier
class VotingClassifier(BaseClassifier):
    def __init__(self, estimators, voting="hard"):
        super().__init__()
        self.estimators = estimators  # list of (name, estimator)
        self.voting = voting

    def fit(self, X, y):
        X, y = self._validate_input(X, y)

        if self.voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'")

        self.fitted_estimators_ = []

        for name, estimator in self.estimators:
            fitted = estimator.fit(X, y)
            self.fitted_estimators_.append((name, fitted))

        return self

    def predict(self, X):
        if not hasattr(self, "fitted_estimators_"):
            raise ValueError("Model not fitted yet.")

        X = np.asarray(X)

        if self.voting == "hard":
            predictions = np.asarray([
                est.predict(X)
                for _, est in self.fitted_estimators_
            ])

            predictions = predictions.T  

            y_pred = np.array([
                np.bincount(sample_preds).argmax()
                for sample_preds in predictions
            ])

            return y_pred

        else: 
            probas = np.asarray([
                est.predict_proba(X)
                for _, est in self.fitted_estimators_
            ])

            avg_proba = np.mean(probas, axis=0)

            return np.argmax(avg_proba, axis=1)

