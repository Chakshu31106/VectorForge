import csv
import os
import time

import numpy as np

from vectorforge.brute_force import BruteForceIndex
from vectorforge.evaluation import mean_recall_at_k
from vectorforge.ivf import IVFIndex
from vectorforge.store import VectorStore

COLUMNS = ["dataset", "algo", "n", "dim", "metric", "k", "num_queries",
           "nlist", "nprobe", "recall", "latency_ms_mean", "latency_ms_p95"]


def time_queries(search_fn, queries, warmup: int = 3):

    for q in queries[:warmup]:
        search_fn(q)

    results = []
    latencies = np.empty(len(queries), dtype=np.float64)
    for i, q in enumerate(queries):
        start = time.perf_counter()
        results.append(search_fn(q))
        latencies[i] = time.perf_counter() - start
    return results, latencies


def benchmark(data, queries, metric: str = "cosine", k: int = 10, nlist=None,
              nprobes=(1, 2, 4, 8, 16, 32), seed: int = 0, dataset: str = "custom"):

    data = np.asarray(data, dtype=np.float32)
    queries = np.asarray(queries, dtype=np.float32)
    if data.ndim != 2 or queries.ndim != 2:
        raise ValueError("data and queries must be 2-D arrays")
    if data.shape[1] != queries.shape[1]:
        raise ValueError("data and queries must have the same dimension")
    if len(data) == 0 or len(queries) == 0:
        raise ValueError("data and queries must not be empty")
    if k <= 0:
        raise ValueError("k must be positive")
    nprobes = list(nprobes)
    if not nprobes or any(p <= 0 for p in nprobes):
        raise ValueError("nprobes must be a non-empty list of positive integers")

    store = VectorStore(dim=data.shape[1], capacity=len(data))
    store.add_batch(None, data)

    base = {"dataset": dataset, "n": len(data), "dim": data.shape[1],
            "metric": metric, "k": k, "num_queries": len(queries)}

    def make_row(algo, nlist_used, nprobe, recall, latencies):
        return {**base, "algo": algo, "nlist": nlist_used, "nprobe": nprobe,
                "recall": float(recall),
                "latency_ms_mean": float(latencies.mean() * 1000),
                "latency_ms_p95": float(np.percentile(latencies, 95) * 1000)}


    bf = BruteForceIndex(store, metric)
    exact, bf_lat = time_queries(lambda q: bf.search(q, k), queries)
    rows = [make_row("brute", 0, 0, 1.0, bf_lat)]

    ivf = IVFIndex(store, metric, nlist=nlist, seed=seed).build()
    nlist_used = len(ivf.centers)

    for nprobe in sorted({min(p, nlist_used) for p in nprobes}):
        approx, lat = time_queries(lambda q: ivf.search(q, k=k, nprobe=nprobe), queries)
        rows.append(make_row("ivf", nlist_used, nprobe,
                             mean_recall_at_k(exact, approx, k), lat))
    return rows


def write_csv(rows, path):

    path = os.fspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows):
    header = (f"{'algo':<6}{'nlist':>6}{'nprobe':>7}{'recall@k':>10}"
              f"{'mean ms':>10}{'p95 ms':>10}")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['algo']:<6}{r['nlist']:>6}{r['nprobe']:>7}"
                     f"{r['recall']:>10.3f}{r['latency_ms_mean']:>10.3f}"
                     f"{r['latency_ms_p95']:>10.3f}")
    return "\n".join(lines)