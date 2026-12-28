import argparse
import json
import sys
import time

import numpy as np

from vectorforge.brute_force import BruteForceIndex
from vectorforge.ivf import IVFIndex
from vectorforge.persistence import load_index, save_index
from vectorforge.store import VectorStore


def _load_npy(path):
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{path} must be a single .npy array")
    return arr


def _read_ids(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _get_queries(args):
    if args.query_vector is not None:
        try:
            values = [float(x) for x in args.query_vector.split(",")]
        except ValueError:
            raise ValueError("--query-vector must be comma-separated numbers, e.g. 0.1,0.2,0.3")
        return np.asarray(values, dtype=np.float32)[None, :]

    queries = _load_npy(args.query)
    if queries.ndim == 1:
        queries = queries[None, :]
    if queries.ndim != 2:
        raise ValueError("--query must hold one vector (D,) or a batch (Q, D)")
    return queries.astype(np.float32, copy=False)



def _cmd_build(args):
    vectors = _load_npy(args.vectors)
    if vectors.ndim != 2:
        raise ValueError("--vectors must be a 2-D array of shape (N, D)")
    if vectors.shape[0] == 0:
        raise ValueError("--vectors is empty")

    ids = _read_ids(args.ids) if args.ids else None

    store = VectorStore(dim=vectors.shape[1], capacity=len(vectors))
    store.add_batch(ids, vectors)

    start = time.perf_counter()
    if args.algo == "ivf":
        index = IVFIndex(
            store, args.metric, nlist=args.nlist, train_size=args.train_size,
            max_iter=args.max_iter, seed=args.seed,
        )
        index.build()
    else:
        index = BruteForceIndex(store, args.metric)
    elapsed = time.perf_counter() - start

    save_index(index, args.output)

    print(f"built {args.algo} index: {len(store)} vectors, dim {store.dim}, "
          f"metric {args.metric}")
    if args.algo == "ivf":
        print(f"clusters (nlist): {len(index.centers)}")
    print(f"build time: {elapsed:.3f}s")
    print(f"saved to: {args.output}")
    return 0


def _cmd_search(args):
    index = load_index(args.index)
    queries = _get_queries(args)

    if isinstance(index, IVFIndex):
        results = index.search_batch(queries, k=args.k, nprobe=args.nprobe)
    else:
        results = index.search_batch(queries, k=args.k)

    if args.json:
        payload = [
            {"query": q, "results": [{"id": i, "score": s} for i, s in res]}
            for q, res in enumerate(results)
        ]
        print(json.dumps(payload))
        return 0

    for q, res in enumerate(results):
        print(f"query {q}:")
        if not res:
            print("  (no results)")
        for rank, (id_, score) in enumerate(res, start=1):
            print(f"  {rank:>2}. id={id_}  score={score:.6f}")
    return 0


def _cmd_info(args):
    index = load_index(args.index)
    store = index.store
    kind = "ivf" if isinstance(index, IVFIndex) else "brute_force"

    print(f"kind: {kind}")
    print(f"metric: {index.metric.name}")
    print(f"vectors: {len(store)}")
    print(f"dim: {store.dim}")
    print(f"vector memory: {store.memory_bytes()} bytes")
    if isinstance(index, IVFIndex):
        sizes = index.list_sizes()
        print(f"clusters (nlist): {len(index.centers)}")
        print(f"cluster size min/mean/max: "
              f"{int(sizes.min())} / {sizes.mean():.1f} / {int(sizes.max())}")
        print(f"index memory: {index.memory_bytes()} bytes")
    return 0



def build_parser():
    parser = argparse.ArgumentParser(
        prog="vectorforge", description="VectorForge: a vector search engine from scratch."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build an index from a .npy file of vectors")
    b.add_argument("--vectors", required=True, help=".npy file of shape (N, D)")
    b.add_argument("--output", required=True, help="where to save the index")
    b.add_argument("--ids", help="text file with one id per line (default: 0..N-1)")
    b.add_argument("--algo", choices=["ivf", "brute"], default="ivf")
    b.add_argument("--metric", choices=["cosine", "euclidean", "dot"], default="cosine")
    b.add_argument("--nlist", type=int, help="IVF clusters (default: about sqrt(N))")
    b.add_argument("--train-size", type=int, help="train k-means on a random sample")
    b.add_argument("--max-iter", type=int, default=25, help="k-means iterations")
    b.add_argument("--seed", type=int, help="random seed for reproducible builds")
    b.set_defaults(func=_cmd_build)

    s = sub.add_parser("search", help="search an index")
    s.add_argument("--index", required=True, help="index file from 'build'")
    group = s.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help=".npy file: one vector (D,) or a batch (Q, D)")
    group.add_argument("--query-vector", help="inline vector, e.g. 0.1,0.2,0.3")
    s.add_argument("--k", type=int, default=10, help="neighbours per query")
    s.add_argument("--nprobe", type=int, default=8, help="IVF clusters to scan")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(func=_cmd_search)

    i = sub.add_parser("info", help="show details about an index")
    i.add_argument("--index", required=True)
    i.set_defaults(func=_cmd_info)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())