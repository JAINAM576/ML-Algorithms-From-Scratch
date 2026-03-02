from core.base_regressor import BaseRegressor
import numpy as np


class Node: 
    def __init__(self,feature=None,threshold=None,left=None,right=None,*,value=None):
        self.feature=feature  # which feature divided with 
        self.threshold=threshold  # which threshold to divide with 
        self.left=left # left node we are pointing to  
        self.right=right # right node we are pointing to 
        self.value=value # value of the node (if leaf node)
    def is_leaf(self):
        return self.value is not None



class DecisionTreeRegressor(BaseRegressor):

    def __init__(self, min_sample_split=2, max_depth=10, n_features=None):
        self.min_sample_split = min_sample_split
        self.max_depth = max_depth
        self.n_features_considered = n_features
        self.root = None

    def fit(self, X, y):
        X,y=self._validate_input(X,y)
        self.n_features_considered = (
            X.shape[1] if not self.n_features_considered
            else min(self.n_features_considered, X.shape[1])
        )
        self.root = self._grow_tree(X, y)
        return self


    def _grow_tree(self, X, y, depth=0):
        samples, features = X.shape

        if depth >= self.max_depth or samples < self.min_sample_split:
            return Node(value=np.mean(y))

        feature_indices = np.random.choice(
            features, self.n_features_considered, replace=False
        )

        best_threshold, best_feature = self._best_split(X, y, feature_indices)

        if best_feature is None:
            return Node(value=np.mean(y))

        left_idx, right_idx = self._split(X[:, best_feature], best_threshold)

        left = self._grow_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._grow_tree(X[right_idx], y[right_idx], depth + 1)

        return Node(best_feature, float(best_threshold), left, right)

    def _best_split(self, X, y, feature_indices):
        best_gain = -1
        split_feature, split_threshold = None, None

        for feature in feature_indices:
            X_column = X[:, feature]
            values = np.sort(np.unique(X_column))
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                gain = self._variance_reduction(y, X_column, threshold)

                if gain > best_gain:
                    best_gain = gain
                    split_feature = feature
                    split_threshold = threshold

        return split_threshold, split_feature

    def _variance_reduction(self, y, X_column, threshold):
        parent_var = np.var(y)
        left_idx, right_idx = self._split(X_column, threshold)

        if len(left_idx) == 0 or len(right_idx) == 0:
            return 0

        n = len(y)
        n_l, n_r = len(left_idx), len(right_idx)

        var_left = np.var(y[left_idx])
        var_right = np.var(y[right_idx])

        child_var = (n_l / n) * var_left + (n_r / n) * var_right

        return parent_var - child_var
    def _split(self,X_column,threshold):
        left_indices=np.argwhere(X_column<=threshold).flatten()
        right_indices=np.argwhere(X_column>threshold).flatten()

        return left_indices,right_indices
    def predict(self,X):
        return np.array([self._traverse_tree(sample,self.root) for sample in X])

    def _traverse_tree(self,x,root_node): 
        if root_node.is_leaf():
            return root_node.value

        if x[root_node.feature]<=root_node.threshold:
            return self._traverse_tree(x,root_node.left)
        return self._traverse_tree(x,root_node.right)
