import numpy as np
from utils.helpers import _validate_inputs

def mse(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    try:
        return np.mean((y_true - y_pred) ** 2)
    except Exception as e:
        print(f"Error in mse: {e}")
        return None
