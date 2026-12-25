import numpy as np
from vectorforge.kmeans import kmeans, _assign
from vectorforge.metrics import EPS, get_metric

def _normalize_rows(x):
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))
    return x / np.maximum(norms, EPS)[:, None]

class IVFIndex:
    def __init__(self, store, metric: str = "cosine", nlist=None,
                 train_size=None, max_iter: int = 25, seed=None):
    
        if nlist is not None and nlist <= 0:
            raise ValueError("nlist must be positive")
        if train_size is not None and train_size <= 0:
            raise ValueError("train_size must be positive")

        self.store = store
        self.metric = get_metric(metric)
        self.nlist = nlist
        self.train_size = train_size
        self.max_iter = max_iter
        self.seed = seed

        self.centers = None          
        self._list_rows = None       
        self._list_offsets = None    


    @property
    def is_built(self):
        return self.centers is not None

    def build(self):
        n = len(self.store)
        if n == 0:
            raise ValueError("cannot build an index on an empty store")

        data = self.store.vectors
        if self.metric.name == "cosine":
            data = _normalize_rows(data)

        nlist = self.nlist if self.nlist is not None else int(round(np.sqrt(n)))
        nlist = max(1, min(nlist, n))

        if self.train_size is not None and self.train_size < n:
            rng = np.random.default_rng(self.seed)
            sample = rng.choice(n, size=self.train_size, replace=False)
            train = data[sample]
            nlist = min(nlist, len(train))
        else:
            train = data

        result = kmeans(train, nlist, max_iter=self.max_iter, seed=self.seed)
        self.centers = result.centers

        if train is data:
            labels = result.labels
        else:
            labels, _ = _assign(data, self.centers, chunk_size=8192)

        counts = np.bincount(labels, minlength=len(self.centers))
        self._list_rows = np.argsort(labels, kind="stable").astype(np.int64)
        self._list_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)

        return self


    def list_rows(self, cluster: int):
        self._require_built()
        return self._list_rows[self._list_offsets[cluster]:self._list_offsets[cluster + 1]]

    def list_sizes(self):
        self._require_built()
        return np.diff(self._list_offsets)

    def memory_bytes(self):
        self._require_built()
        return self.centers.nbytes + self._list_rows.nbytes + self._list_offsets.nbytes

    def _require_built(self):
        if not self.is_built:
            raise RuntimeError("index is not built yet: call build() first")