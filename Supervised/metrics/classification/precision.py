import numpy as np 
from metrics.classification.confusion_matrix import confusion_matrix

def precision_score(y_true, y_pred):
    cm, labels = confusion_matrix(y_true, y_pred)

    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp

    precision_per_class = np.divide(
        tp,
        tp + fp,
        where=(tp + fp) != 0
    )

    return np.mean(precision_per_class)
