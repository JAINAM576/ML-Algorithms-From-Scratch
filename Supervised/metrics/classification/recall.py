import numpy as np 
from metrics.classification.confusion_matrix import confusion_matrix

def recall_score(y_true, y_pred):
    cm, labels = confusion_matrix(y_true, y_pred)

    tp = np.diag(cm)
    fn = np.sum(cm, axis=1) - tp

    recall_per_class = np.divide(
        tp,
        tp + fn,
        where=(tp + fn) != 0
    )

    return np.mean(recall_per_class)
