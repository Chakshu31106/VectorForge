import numpy as np
from vectorforge.metrics import euclidean_squared

def kmeans_plusplus_init(data, k: int, seed=None):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D array of shape (N, D)")

    n = data.shape[0]
    if k <= 0:
        raise ValueError("k must be positive")
    if k > n:
        raise ValueError(f"k={k} is larger than the number of points ({n})")

    rng = np.random.default_rng(seed)
    centers = np.empty((k, data.shape[1]), dtype=np.float32)

    first = int(rng.integers(n))
    centers[0] = data[first]

    d2 = euclidean_squared(centers[0], data)

    for c in range(1, k):
        total = float(d2.sum())
        if total <= 0.0:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / total))
        centers[c] = data[idx]
        
        d2 = np.minimum(d2, euclidean_squared(centers[c], data))

    return centers