import numpy as np 
def _validate_inputs(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must have at least one element")

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return y_true, y_pred
