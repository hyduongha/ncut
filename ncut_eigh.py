import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from datetime import datetime
import argparse
import os
import re
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_matrix
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from skimage import color, io


# ============================================================
# Utilities for eigenvectors
# ============================================================
def _normalize(v: np.ndarray, eps: float = 1e-12):
    v = np.asarray(v, dtype=complex)
    norm = np.linalg.norm(v)
    if norm < eps:
        return v, 0.0
    return v / norm, float(norm)


def _canonicalize_phase(v: np.ndarray) -> np.ndarray:
    """Fix the global phase using the largest-magnitude component."""
    v = np.asarray(v, dtype=complex)
    v, norm = _normalize(v)
    if norm == 0:
        return v

    idx = int(np.argmax(np.abs(v)))
    phase = np.angle(v[idx])
    return v * np.exp(-1j * phase)
