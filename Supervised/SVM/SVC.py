import numpy as np 
from core.base_classifier import BaseClassifier
class SVC(BaseClassifier): 
    def __init__(self,learning_rate=0.01,lambda_params=0.01,n_iters=100):
        self.learning_rate=learning_rate 
        self.lambda_params=lambda_params
        self.n_iters=n_iters 
    
    def fit(self,X,y):
        n_samples,n_features=X.shape 
        y_=np.where(y==0,-1,1)

        self.w=np.zeros(n_features)
        self.b=0 
        
        for _ in range(self.n_iters):
            for i ,x_i in enumerate(X):
                condition=y_[i]*(np.dot(x_i,self.w)-self.b)>=1
                if condition:
                    self.w-=self.learning_rate*(2*self.lambda_params*self.w)
                else:
                    self.w-=self.learning_rate*(2*self.lambda_params*self.w- y_[i] * x_i)
                    self.b-=self.learning_rate*y_[i]
        return self
    
    def predict(self,X):
        approx=np.dot(X,self.w)-self.b 
        return np.sign(approx)