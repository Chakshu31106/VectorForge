import numpy as np
from vectorforge.metrics import get_metric


class BruteForceIndex:
    def __init__(self, store, metric: str = "cosine"):
        self.store = store
        self.metric = get_metric(metric)


    def _top_k_rows(self, scores, k):
     
        key = -scores if self.metric.higher_is_better else scores  
        n = key.shape[1]

        if k < n:
            part = np.argpartition(key, k - 1, axis=1)[:, :k]      
        else:
            part = np.tile(np.arange(n), (key.shape[0], 1))

        part_keys = np.take_along_axis(key, part, axis=1)
        order = np.argsort(part_keys, axis=1, kind="stable")   
        return np.take_along_axis(part, order, axis=1)

    def _format(self, scores, rows):
        results = []
        for q in range(rows.shape[0]):
            results.append(
                [(self.store.id_of(int(r)), float(scores[q, r])) for r in rows[q]]
            )
        return results


    def search(self, query, k: int = 10):
        if k <= 0:
            raise ValueError("k must be positive")

        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError("query must be a 1-D vector")

        n = len(self.store)
        if n == 0:
            return []
        k = min(k, n)

        scores = self.metric.fn(query, self.store.vectors)[None, :]  # (1, N)
        rows = self._top_k_rows(scores, k)
        return self._format(scores, rows)[0]



    def search_batch(self, queries, k: int = 10, chunk_size: int = 128):
        if k <= 0:
            raise ValueError("k must be positive")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2:
            raise ValueError("queries must be a 2-D array of shape (Q, dim)")

        n = len(self.store)
        if n == 0:
            return [[] for _ in range(queries.shape[0])]
        k = min(k, n)

        results = []
        for start in range(0, queries.shape[0], chunk_size):
            chunk = queries[start : start + chunk_size]
            scores = self.metric.fn(chunk, self.store.vectors)    
            rows = self._top_k_rows(scores, k)
            results.extend(self._format(scores, rows))
        return results