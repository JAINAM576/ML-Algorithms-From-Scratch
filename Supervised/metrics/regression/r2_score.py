import numpy as np
from utils.helpers import _validate_inputs

def r2_score(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    try:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / ss_tot
    except Exception as e:
        print(f"Error in r2_score: {e}")
        return None
