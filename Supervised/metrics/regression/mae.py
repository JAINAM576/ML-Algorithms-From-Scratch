
import numpy as np
from utils.helpers import _validate_inputs

def mae(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    try:
        return np.mean(np.abs(y_true - y_pred))
    except Exception as e:
        print(f"Error in mae: {e}")
        return None
