import argparse
import os

from vectorforge.benchmark import (environment_info, format_table, run_suite,
                                   write_csv)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", default="1000,10000,100000",
                   help="comma-separated dataset sizes")
    p.add_argument("--datasets", default="clustered,random",
                   help="comma-separated: clustered, random")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--metric", choices=["cosine", "euclidean", "dot"], default="cosine")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--nprobes", default="1,2,4,8,16,32,64")
    p.add_argument("--repeats", type=int, default=3,
                   help="timing passes per query; the median is kept")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="benchmarks/results/all_runs.csv")
    args = p.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    datasets = [x.strip() for x in args.datasets.split(",")]
    nprobes = [int(x) for x in args.nprobes.split(",")]

    rows = run_suite(sizes, datasets, dim=args.dim, metric=args.metric, k=args.k,
                     n_queries=args.queries, nprobes=nprobes, repeats=args.repeats,
                     seed=args.seed, progress=print)


    keys = []
    for r in rows:
        key = (r["dataset"], r["n"])
        if key not in keys:
            keys.append(key)
    for dataset, n in keys:
        group = [r for r in rows if (r["dataset"], r["n"]) == (dataset, n)]
        print(f"\n=== {dataset}  n={n}  dim={args.dim}  metric={args.metric}  k={args.k} ===")
        print(format_table(group))

    write_csv(rows, args.output)

    out_dir = os.path.dirname(args.output) or "."
    with open(os.path.join(out_dir, "environment.txt"), "w", encoding="utf-8") as f:
        for key, value in environment_info().items():
            f.write(f"{key}: {value}\n")
        f.write(f"command: {vars(args)}\n")

    print(f"\nresults written to {args.output}")


if __name__ == "__main__":
    main()