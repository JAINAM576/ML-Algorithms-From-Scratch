import numpy as np
from metrics.regression.r2_score import r2_score
from utils.helpers import _validate_inputs

def adjusted_r2_score(y_true, y_pred, no_of_samples, no_of_features):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    try :
        score=r2_score(y_true,y_pred)
        return 1 - (1 - score) * (no_of_samples - 1) / (no_of_samples - no_of_features - 1)
    except Exception as e:
        print(f"Error in adjusted_r2_score: {e}")
        return None
