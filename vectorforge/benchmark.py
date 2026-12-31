import csv
import os
import platform
import time

import numpy as np

from vectorforge.brute_force import BruteForceIndex
from vectorforge.evaluation import mean_recall_at_k
from vectorforge.ivf import IVFIndex
from vectorforge.store import VectorStore
from vectorforge.synthetic import make_clustered, make_random

MB = 1024 * 1024

COLUMNS = ["dataset", "algo", "n", "dim", "metric", "k", "num_queries",
           "nlist", "nprobe", "recall", "latency_ms_mean", "latency_ms_p95",
           "build_time_s", "memory_mb", "index_mb", "speedup"]


def time_queries(search_fn, queries, warmup: int = 3, repeats: int = 1):
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    for q in queries[:warmup]:
        search_fn(q)

    results = None
    runs = np.empty((repeats, len(queries)), dtype=np.float64)
    for r in range(repeats):
        current = []
        for i, q in enumerate(queries):
            start = time.perf_counter()
            current.append(search_fn(q))
            runs[r, i] = time.perf_counter() - start
        if results is None:
            results = current
    return results, np.median(runs, axis=0)


def benchmark(data, queries, metric: str = "cosine", k: int = 10, nlist=None,
              nprobes=(1, 2, 4, 8, 16, 32), seed: int = 0, dataset: str = "custom",
              repeats: int = 1):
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
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    nprobes = list(nprobes)
    if not nprobes or any(p <= 0 for p in nprobes):
        raise ValueError("nprobes must be a non-empty list of positive integers")

    store = VectorStore(dim=data.shape[1], capacity=len(data))
    store.add_batch(None, data)
    vector_bytes = store.memory_bytes()

    base = {"dataset": dataset, "n": len(data), "dim": data.shape[1],
            "metric": metric, "k": k, "num_queries": len(queries)}

    def make_row(algo, nlist_used, nprobe, recall, latencies,
                 build_time, index_bytes, bf_mean_ms):
        mean_ms = float(latencies.mean() * 1000)
        return {**base, "algo": algo, "nlist": nlist_used, "nprobe": nprobe,
                "recall": float(recall),
                "latency_ms_mean": mean_ms,
                "latency_ms_p95": float(np.percentile(latencies, 95) * 1000),
                "build_time_s": float(build_time),
                "memory_mb": (vector_bytes + index_bytes) / MB,
                "index_mb": index_bytes / MB,
                "speedup": bf_mean_ms / mean_ms}


    bf = BruteForceIndex(store, metric)
    exact, bf_lat = time_queries(lambda q: bf.search(q, k), queries, repeats=repeats)
    bf_mean_ms = float(bf_lat.mean() * 1000)
    rows = [make_row("brute", 0, 0, 1.0, bf_lat, 0.0, 0, bf_mean_ms)]

    ivf = IVFIndex(store, metric, nlist=nlist, seed=seed)
    start = time.perf_counter()
    ivf.build()
    build_time = time.perf_counter() - start
    nlist_used = len(ivf.centers)
    index_bytes = ivf.memory_bytes()

    for nprobe in sorted({min(p, nlist_used) for p in nprobes}):
        approx, lat = time_queries(lambda q: ivf.search(q, k=k, nprobe=nprobe),
                                   queries, repeats=repeats)
        rows.append(make_row("ivf", nlist_used, nprobe,
                             mean_recall_at_k(exact, approx, k), lat,
                             build_time, index_bytes, bf_mean_ms))
    return rows


def run_suite(sizes, datasets=("clustered", "random"), dim: int = 128,
              metric: str = "cosine", k: int = 10, n_queries: int = 200,
              nprobes=(1, 2, 4, 8, 16, 32, 64), repeats: int = 3,
              seed: int = 0, progress=None):
    makers = {"clustered": make_clustered, "random": make_random}
    sizes = list(sizes)
    datasets = list(datasets)
    if not sizes:
        raise ValueError("sizes must not be empty")
    unknown = [d for d in datasets if d not in makers]
    if not datasets or unknown:
        raise ValueError(f"datasets must be a non-empty subset of {list(makers)}; "
                         f"got unknown: {unknown}")

    rows = []
    for dataset in datasets:
        for n in sizes:
            if progress:
                progress(f"running {dataset}  n={n}  dim={dim}")
            data, queries = makers[dataset](n, dim, n_queries, seed=seed)
            rows.extend(benchmark(data, queries, metric=metric, k=k, nprobes=nprobes,
                                  repeats=repeats, seed=seed, dataset=dataset))
    return rows


def environment_info():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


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
              f"{'mean ms':>10}{'p95 ms':>10}{'speedup':>9}"
              f"{'build s':>9}{'mem MB':>9}{'index MB':>10}")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['algo']:<6}{r['nlist']:>6}{r['nprobe']:>7}"
                     f"{r['recall']:>10.3f}{r['latency_ms_mean']:>10.3f}"
                     f"{r['latency_ms_p95']:>10.3f}{r['speedup']:>9.2f}"
                     f"{r['build_time_s']:>9.3f}{r['memory_mb']:>9.2f}"
                     f"{r['index_mb']:>10.3f}")
    return "\n".join(lines)
