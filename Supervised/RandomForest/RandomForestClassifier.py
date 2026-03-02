import numpy as np
from collections import Counter
from DecisionTree.DecisionTreeClassifier import DecisionTreeClassifier
from core.base_classifier import BaseClassifier


class RandomForestClassifier(BaseClassifier):
    def __init__(self,n_trees=10,max_depth=10,min_sample_split=2,n_features=None):
        self.n_trees=n_trees 
        self.max_depth=max_depth
        self.min_sample_split=min_sample_split
        self.n_features=n_features
        self.trees=[]
    
    def fit(self,X,y):
        X = np.array(X)
        y = np.array(y)
        for i in range(self.n_trees):
            tree=DecisionTreeClassifier(min_sample_split=self.min_sample_split,max_depth=self.max_depth,n_features=self.n_features)

            # not fit whole data but instead of sample of data 
            X_sample,y_sample=self._bootstrap_sample(X,y)
            tree.fit(X_sample,y_sample)
            self.trees.append(tree)
        return self
        
        
    def _bootstrap_sample(self,X,y):
        n_samples=X.shape[0]
        indices=np.random.choice(n_samples,n_samples,replace=True)
        return X[indices],y[indices]
    
    def _most_common_value(self,y):
        counter=Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self,X):
        predictions=np.array([tree.predict(X) for tree in self.trees])
        tree_preds=np.swapaxes(predictions,0,1)
        # suppose we have 3 trees
        # Shape:(no_of_trees,no_of_samples)
        # [[0,0,1,1,0],[0,1,1,1,0],[0,0,0,0,1]] -> (3,5)
        # swapaxes -> (5,3)
        # [[0,0,0],[0,1,0],[1,1,0],[1,1,0],[0,0,1]] 
        final_predictions=np.array([self._most_common_value(pred) for pred in tree_preds])
        return final_predictions