import argparse
from vectorforge.plotting import load_rows, make_all_plots

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="benchmarks/results/all_runs.csv")
    p.add_argument("--output-dir", default="benchmarks/plots")
    p.add_argument("--target-recall", type=float, default=0.95,
                   help="recall that IVF must reach to count in the scaling plot")
    args = p.parse_args()

    rows = load_rows(args.input)
    for path in make_all_plots(rows, args.output_dir, args.target_recall):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()