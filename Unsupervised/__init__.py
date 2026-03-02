import sys
import os

# Add Unsupervised directory to sys.path so that internal imports like
# "from core.base_clusterer import BaseClusterer" resolve correctly
# regardless of where the script is run from.
_UNSUPERVISED_DIR = os.path.dirname(os.path.abspath(__file__))
if _UNSUPERVISED_DIR not in sys.path:
    sys.path.insert(0, _UNSUPERVISED_DIR)
