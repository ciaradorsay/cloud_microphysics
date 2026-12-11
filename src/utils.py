import hashlib
import json

import numpy as np
from PySDM.dynamics.collisions.collision_kernels import Geometric, Hydrodynamic


def cache_key(**kw):
    """Helps load prior runs without rerunning, if parameters are the same."""
    blob = json.dumps(kw, sort_keys=True, default=str).encode()
    return hashlib.md5(blob).hexdigest()[:12]


def collision_kernel_from(E):
    """Turn the E entry ('0.5', '1.0', 'hydrodynamic', ...) into a PySDM kernel.

    Geometric(collection_efficiency=E): K = E * pi (r1 + r2)^2 |v1 - v2|.
        Constant E for every pair of drops.  Simple to sweep, but in reality
        E depends strongly on r1 and r2 (W&H Fig. 6.20: E is tiny for
        collectors < ~20 um).
    Hydrodynamic(): Berry (1967) size-dependent collection efficiency.
        More realistic, cannot be tuned with a single number.
    """
    if str(E).lower() == "hydrodynamic":
        return Hydrodynamic()
    return Geometric(collection_efficiency=float(E))


def weighted_percentile(values, weights, q):
    """q-th percentile (0-100) of `values` with weights.  NaN if empty."""
    if values.size == 0 or weights.sum() <= 0:
        return np.nan
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = np.cumsum(w) / w.sum()
    return float(np.interp(q / 100.0, cdf, v))
