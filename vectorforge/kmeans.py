from dataclasses import dataclass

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


@dataclass
class KMeansResult:
    centers: np.ndarray  
    labels: np.ndarray    
    inertia: float        
    n_iter: int           


def _assign(data, centers, chunk_size):

    n = data.shape[0]
    labels = np.empty(n, dtype=np.int64)
    d2 = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dist = euclidean_squared(data[start:end], centers)   # (chunk, k)
        best = dist.argmin(axis=1)
        labels[start:end] = best
        d2[start:end] = dist[np.arange(end - start), best]
    return labels, d2


def _update(data, labels, d2, k):
    counts = np.bincount(labels, minlength=k)
    nonempty = counts > 0

    # sort points by label, then sum every cluster in one pass
    order = np.argsort(labels, kind="stable")
    starts = np.cumsum(counts) - counts
    sums = np.add.reduceat(data[order], starts[nonempty], axis=0, dtype=np.float64)

    new_centers = np.empty((k, data.shape[1]), dtype=np.float32)
    new_centers[nonempty] = (sums / counts[nonempty, None]).astype(np.float32)

    empty = np.flatnonzero(~nonempty)
    if empty.size > 0:
        farthest = np.argsort(d2)[::-1][: empty.size]
        new_centers[empty] = data[farthest]

    return new_centers


def kmeans(data, k: int, max_iter: int = 50, tol: float = 1e-4,
           seed=None, chunk_size: int = 8192) -> KMeansResult:

    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D array of shape (N, D)")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    centers = kmeans_plusplus_init(data, k, seed=seed) 
    prev_labels = None
    n_iter = 0

    for _ in range(max_iter):
        n_iter += 1
        labels, d2 = _assign(data, centers, chunk_size)

        if prev_labels is not None and np.array_equal(labels, prev_labels):
            break

        new_centers = _update(data, labels, d2, k)
        shift = float(np.sqrt(((new_centers - centers) ** 2).sum(axis=1).max()))
        centers = new_centers
        prev_labels = labels

        if shift <= tol:
            break

    labels, d2 = _assign(data, centers, chunk_size)
    return KMeansResult(centers=centers, labels=labels,
                        inertia=float(d2.sum()), n_iter=n_iter)