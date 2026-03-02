import numpy as np
from metrics.regression.mse import mse
from utils.helpers import _validate_inputs

def rmse(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    
    try:
        return np.sqrt(mse(y_true, y_pred))
    except Exception as e:
        print(f"Error in rmse: {e}")
        return None
