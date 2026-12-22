
import numpy as np
from vectorforge.metrics import get_metric


class BruteForceIndex:
    def __init__(self, store, metric: str = "cosine"):
        self.store = store
        self.metric = get_metric(metric)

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

        scores = self.metric.fn(query, self.store.vectors)


        key = -scores if self.metric.higher_is_better else scores

        if k < n:
            top = np.argpartition(key, k - 1)[:k]  
        else:
            top = np.arange(n)
        top = top[np.argsort(key[top])]           

        return [(self.store.id_of(int(row)), float(scores[row])) for row in top]