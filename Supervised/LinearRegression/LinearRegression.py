# from pathlib import Path
# import os 
# ROOT = Path.cwd().parent.parent  
# os.chdir(ROOT)

from core.base_regressor import BaseRegressor
import numpy as np


class LinearRegression(BaseRegressor):

    def __init__(self, fit_intercept=True):
        super().__init__()
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        if self.fit_intercept:
                ones = np.ones((X.shape[0], 1))
                X = np.concatenate((ones, X), axis=1)

        Xt = np.transpose(X)
        XtX = np.dot(Xt, X)
        Xty = np.dot(Xt, y)

        beta = np.linalg.inv(XtX).dot(Xty)
        # beta = np.linalg.solve(XtX, Xty)
    #  =============== Reason====================
        # Factorizing XtX (LU decomposition)

        # Solving triangular systems
        # No inverse is ever formed.
    # ============== END ============    
        if self.fit_intercept:
            self.intercept_ = beta[0]
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0
            self.coef_ = beta

        return self   


    def predict(self, X):
            X = np.asarray(X)
            return np.dot(X, self.coef_)+ self.intercept_
