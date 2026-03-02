import sys
import os

# Add Supervised1 directory to sys.path so that internal imports like
# "from core.base_classifier import BaseClassifier" resolve correctly
# regardless of where the script is run from.
_SUPERVISED1_DIR = os.path.dirname(os.path.abspath(__file__))
if _SUPERVISED1_DIR not in sys.path:
    sys.path.insert(0, _SUPERVISED1_DIR)
