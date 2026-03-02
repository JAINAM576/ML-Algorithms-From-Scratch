import numpy as np 
from metrics.classification.precision import precision_score
from metrics.classification.recall import recall_score

def f1_score(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)
