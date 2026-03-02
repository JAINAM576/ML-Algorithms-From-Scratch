import numpy as np
from utils.helpers import _validate_inputs

def accuracy(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    try:
        correct = np.sum(y_true == y_pred)
        return correct / len(y_true)
    except Exception as e:
        print(f"Error in accuracy: {e}")
        return None
