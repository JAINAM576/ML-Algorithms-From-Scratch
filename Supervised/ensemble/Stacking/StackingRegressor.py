import numpy as np
from core.base_regressor import BaseRegressor


class StackingRegressor(BaseRegressor):
    def __init__(self, estimators, meta_estimator, n_folds=5):
        self.estimators = estimators        # list of (name, model)
        self.meta_estimator = meta_estimator
        self.n_folds = n_folds

    def fit(self, X, y):
        X, y = self._validate_input(X, y)
        n_samples = X.shape[0]

        meta_features = np.zeros((n_samples, len(self.estimators)))

        indices = np.arange(n_samples)
        fold_size = n_samples // self.n_folds

        for model_index, (name, model) in enumerate(self.estimators):

            oof_predictions = np.zeros(n_samples)

            for fold in range(self.n_folds):

                start = fold * fold_size
                end = (fold + 1) * fold_size if fold != self.n_folds - 1 else n_samples

                val_idx = indices[start:end]
                train_idx = np.concatenate((indices[:start], indices[end:]))

                X_train, y_train = X[train_idx], y[train_idx]
                X_val = X[val_idx]

                fresh_model = type(model)(**model.get_params())
                fresh_model.fit(X_train, y_train)
                preds = fresh_model.predict(X_val)
                oof_predictions[val_idx] = preds
            meta_features[:, model_index] = oof_predictions
            model.fit(X, y)

        self.meta_estimator.fit(meta_features, y)

        return self

    def predict(self, X):
        X = np.asarray(X)

        meta_features = []

        for name, model in self.estimators:
            preds = model.predict(X)
            meta_features.append(preds)

        meta_features = np.column_stack(meta_features)

        return self.meta_estimator.predict(meta_features)