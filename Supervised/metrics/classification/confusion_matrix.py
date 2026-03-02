import numpy as np
from utils.helpers import _validate_inputs


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    labels = np.unique(np.concatenate((y_true, y_pred)))
    label_to_idx = {label: i for i, label in enumerate(labels)}

    confusion_matrix = np.zeros((len(labels), len(labels)), dtype=int)

    for true, predicted in zip(y_true, y_pred):
        confusion_matrix[label_to_idx[true], label_to_idx[predicted]] += 1

    return confusion_matrix, labels
