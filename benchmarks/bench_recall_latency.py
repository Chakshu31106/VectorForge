import argparse
from vectorforge.benchmark import benchmark, format_table, write_csv
from vectorforge.synthetic import make_clustered, make_random


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["clustered", "random"], default="clustered")
    p.add_argument("--n", type=int, default=10000, help="number of vectors")
    p.add_argument("--dim", type=int, default=128, help="vector dimension")
    p.add_argument("--queries", type=int, default=200, help="number of queries")
    p.add_argument("--metric", choices=["cosine", "euclidean", "dot"], default="cosine")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--nlist", type=int, help="IVF clusters (default: about sqrt(N))")
    p.add_argument("--nprobes", default="1,2,4,8,16,32",
                   help="comma-separated nprobe values to test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="benchmarks/results/recall_latency.csv")
    args = p.parse_args()

    nprobes = [int(x) for x in args.nprobes.split(",")]

    if args.dataset == "clustered":
        data, queries = make_clustered(args.n, args.dim, args.queries, seed=args.seed)
    else:
        data, queries = make_random(args.n, args.dim, args.queries, seed=args.seed)

    print(f"dataset={args.dataset} n={args.n} dim={args.dim} metric={args.metric} "
          f"k={args.k} queries={args.queries}")
    rows = benchmark(data, queries, metric=args.metric, k=args.k, nlist=args.nlist,
                     nprobes=nprobes, seed=args.seed, dataset=args.dataset)
    print(format_table(rows))

    write_csv(rows, args.output)
    print(f"\nresults written to {args.output}")


if __name__ == "__main__":
    main()