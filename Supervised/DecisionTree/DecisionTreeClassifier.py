from core.base_classifier import BaseClassifier
import numpy as np
from collections import Counter

class Node: 
    def __init__(self,feature=None,threshold=None,left=None,right=None,*,value=None):
        self.feature=feature  # which feature divided with 
        self.threshold=threshold  # which threshold to divide with 
        self.left=left # left node we are pointing to  
        self.right=right # right node we are pointing to 
        self.value=value # value of the node (if leaf node)
    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier(BaseClassifier):
    def __init__(self,criterion="gini",min_sample_split=2,max_depth=10,n_features=None):
        super().__init__() 
        self.criterion=criterion
        self.min_sample_split=min_sample_split
        self.max_depth= max_depth
        self.n_features_considered=n_features   ## will use specific no of features for split 
        self.root=None 

    def fit(self,X,y):
        X,y=self._validate_input(X,y)
        self.n_features_considered = X.shape[1] if not self.n_features_considered else min(self.n_features_considered,X.shape[1])
        self.root=self._grow_tree(X,y,depth=0)
        return self
        
    def _grow_tree(self,X,y,depth=0):
        samples,features=X.shape 
        unique_classes=len(np.unique(y))
        # check stopping condition
        if(depth>=self.max_depth or unique_classes==1 or samples<self.min_sample_split):
            leaf_value=self._most_common_value(y)
            return Node(value=leaf_value) 
        
        feature_indices=np.random.choice(features,self.n_features_considered,replace=False)
        # find the best split 
        best_threshold,best_feature=self._best_split(X,y,feature_indices)
        # create child node 
        left_index,right_index=self._split(X[:,best_feature],best_threshold)

        left=self._grow_tree(X[left_index,:],y[left_index],depth+1)
        right=self._grow_tree(X[right_index,:],y[right_index],depth+1)

        return Node(best_feature,best_threshold,left,right)
    
    def _most_common_value(self,y):
        counter=Counter(y)
        return counter.most_common(1)[0][0]
         
    def _best_split(self,X,y,feature_indices):
        best_gain=-1 
        split_feature,split_threshold=None,None   
        for feature in feature_indices:
            X_column=X[:,feature]
            sorted_values = np.sort(np.unique(X_column))
            thresholds = (sorted_values[:-1] + sorted_values[1:]) / 2
            for threshold in thresholds:
                gain=self._information_gain(y,X_column,threshold)
                if gain>best_gain:
                    best_gain=gain
                    split_feature=feature
                    split_threshold=threshold
        return split_threshold,split_feature
    
    def _information_gain(self,y,X_column,threshold) :
        # parent (data) entropy 
        parent_entropy=self._impurity(y)
        # children 
        left_index,right_index=self._split(X_column,threshold)
        n=len(y)
        n_l,n_r=len(left_index),len(right_index)
        # weighted avg entropy of childer
        if n_l==0 or n_r==0:
            return 0  
        
        entropy_left,entropy_right=self._impurity(y[left_index]),self._impurity(y[right_index])
        child_entropy=(n_l/n)*entropy_left + (n_r/n)*entropy_right 

        # calculate the information gain
        information_gain=parent_entropy-child_entropy
        return information_gain

    def _split(self,X_column,threshold):
        left_indices=np.argwhere(X_column<=threshold).flatten()
        right_indices=np.argwhere(X_column>threshold).flatten()

        return left_indices,right_indices

           
    def _entropy(self,y):
        # y=[1,2,3,1,2]
        # binhist=[0,2,2,1]
        binhist=np.bincount(y)
        prob=binhist/len(y)
        
        return -np.sum([p*np.log2(p)  for p in prob if p>0])

    def _gini(self, y):
        binhist = np.bincount(y)
        prob = binhist / len(y)
        return 1 - np.sum(prob ** 2)

    def _impurity(self, y):
        if self.criterion == "entropy":
            return self._entropy(y)
        return self._gini(y)
    
    def predict(self,X):
        return np.array([self._traverse_tree(sample,self.root) for sample in X])

    def _traverse_tree(self,x,root_node): 
        if root_node.is_leaf():
            return root_node.value
        

        if x[root_node.feature]<=root_node.threshold:
            return self._traverse_tree(x,root_node.left)
        return self._traverse_tree(x,root_node.right)
