import numpy as np

def _check(n, dim, n_queries):
    if n <= 0 or dim <= 0 or n_queries <= 0:
        raise ValueError("n, dim and n_queries must be positive")


def make_clustered(n, dim, n_queries=100, n_clusters=50, separation=10.0,
                   spread=1.0, seed=0):
    _check(n, dim, n_queries)
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive")

    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)) * separation

    def sample(count):
        labels = rng.integers(n_clusters, size=count)
        return (centers[labels] + rng.standard_normal((count, dim)) * spread).astype(np.float32)

    return sample(n), sample(n_queries)


def make_random(n, dim, n_queries=100, seed=0):
    _check(n, dim, n_queries)
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((n_queries, dim)).astype(np.float32)
    return data, queries