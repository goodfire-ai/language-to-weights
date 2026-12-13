from __future__ import annotations

import numpy as np


def _to_vec(x):
    """
    Return a 1-D float32 numpy vector or None.
    Handles inputs shaped (768,), (1, 768), (768, 1), or (1,) object arrays.
    """
    if x is None:
        return None

    v = np.asarray(x, dtype=object)

    if v.ndim == 1 and v.size == 1 and isinstance(v[0], (list, tuple, np.ndarray)):
        v = np.asarray(v[0], dtype=np.float32)

    v = np.asarray(v, dtype=np.float32)

    if v.ndim == 0:
        return np.array([v], dtype=np.float32)
    if v.ndim == 1:
        return v
    return v.reshape(-1)


def cosine(a, b, clip=True):
    """Compute cosine similarity using NumPy only."""
    a = _to_vec(a)
    b = _to_vec(b)
    if a is None or b is None:
        return 0.0
    if a.shape != b.shape:
        return 0.0
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return 0.0

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    cos_val = float(np.dot(a, b) / denom)

    if clip:
        return max(0.0, min(1.0, cos_val))
    return cos_val
