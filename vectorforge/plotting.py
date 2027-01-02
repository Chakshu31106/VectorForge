import csv
import os
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt 

_INT_COLUMNS = {"n", "dim", "k", "num_queries", "nlist", "nprobe"}
_STR_COLUMNS = {"dataset", "algo", "metric"}


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if key in _STR_COLUMNS:
                    row[key] = value
                elif key in _INT_COLUMNS:
                    row[key] = int(value)
                else:
                    row[key] = float(value)
            rows.append(row)
    if not rows:
        raise ValueError(f"no benchmark rows found in {path}")
    return rows


def best_ivf_at_recall(rows, dataset, n, target):
    candidates = [r for r in rows
                  if r["algo"] == "ivf" and r["dataset"] == dataset
                  and r["n"] == n and r["recall"] >= target]
    if not candidates:
        return None
    return min(candidates, key=lambda r: r["latency_ms_mean"])


def _datasets(rows):
    seen = []
    for r in rows:
        if r["dataset"] not in seen:
            seen.append(r["dataset"])
    return seen


def _sizes(rows, dataset):
    return sorted({r["n"] for r in rows if r["dataset"] == dataset})


def _ivf(rows, dataset, n):
    return sorted((r for r in rows
                   if r["algo"] == "ivf" and r["dataset"] == dataset and r["n"] == n),
                  key=lambda r: r["nprobe"])


def _brute(rows, dataset, n):
    for r in rows:
        if r["algo"] == "brute" and r["dataset"] == dataset and r["n"] == n:
            return r
    return None


def _new_figure(n_panels, width=5.5, height=4.2):
    fig, axes = plt.subplots(1, n_panels, figsize=(width * n_panels, height),
                             squeeze=False)
    return fig, axes[0]


def _save(fig, path):
    path = os.fspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_recall_vs_nprobe(rows, path):
    datasets = _datasets(rows)
    fig, axes = _new_figure(len(datasets))
    for ax, dataset in zip(axes, datasets):
        for n in _sizes(rows, dataset):
            ivf = _ivf(rows, dataset, n)
            if ivf:
                ax.plot([r["nprobe"] for r in ivf], [r["recall"] for r in ivf],
                        marker="o", label=f"N = {n:,}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("nprobe (clusters scanned)")
        ax.set_ylabel("Recall@K")
        ax.set_title(f"{dataset} data")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    return _save(fig, path)


def plot_recall_vs_latency(rows, path):
    datasets = _datasets(rows)
    fig, axes = _new_figure(len(datasets))
    for ax, dataset in zip(axes, datasets):
        for n in _sizes(rows, dataset):
            ivf = _ivf(rows, dataset, n)
            if not ivf:
                continue
            line, = ax.plot([r["latency_ms_mean"] for r in ivf],
                            [r["recall"] for r in ivf], marker="o", label=f"IVF, N = {n:,}")
            bf = _brute(rows, dataset, n)
            if bf:
                ax.plot([bf["latency_ms_mean"]], [1.0], marker="*", markersize=14,
                        linestyle="none", color=line.get_color(),
                        markeredgecolor="black")
        ax.plot([], [], marker="*", linestyle="none", color="gray",
                markeredgecolor="black", label="brute force")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("mean query latency (ms, log scale)")
        ax.set_ylabel("Recall@K")
        ax.set_title(f"{dataset} data")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    return _save(fig, path)


def plot_scaling(rows, path, target_recall=0.95):
    datasets = _datasets(rows)
    fig, axes = _new_figure(len(datasets))
    for ax, dataset in zip(axes, datasets):
        sizes = _sizes(rows, dataset)
        brute = [(n, _brute(rows, dataset, n)) for n in sizes]
        brute = [(n, r["latency_ms_mean"]) for n, r in brute if r]
        if brute:
            ax.plot([n for n, _ in brute], [v for _, v in brute],
                    marker="o", label="brute force")

        best = [(n, best_ivf_at_recall(rows, dataset, n, target_recall)) for n in sizes]
        best = [(n, r) for n, r in best if r]
        if best:
            ax.plot([n for n, _ in best], [r["latency_ms_mean"] for _, r in best],
                    marker="s", label=f"IVF (fastest with recall >= {target_recall})")
            for n, r in best:
                ax.annotate(f"nprobe={r['nprobe']}", (n, r["latency_ms_mean"]),
                            textcoords="offset points", xytext=(4, -12), fontsize=7)
        else:
            ax.text(0.5, 0.5, f"no IVF setting reached\nrecall {target_recall}",
                    transform=ax.transAxes, ha="center", va="center", color="gray")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dataset size N (log scale)")
        ax.set_ylabel("mean query latency (ms, log scale)")
        ax.set_title(f"{dataset} data")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(loc="upper left")
    return _save(fig, path)


def plot_memory_build(rows, path):
    fig, (ax_mem, ax_build) = _new_figure(2)

    first = _datasets(rows)[0]
    sizes = _sizes(rows, first)
    mem_brute, mem_ivf = [], []
    for n in sizes:
        bf = _brute(rows, first, n)
        ivf = _ivf(rows, first, n)
        mem_brute.append(bf["memory_mb"] if bf else float("nan"))
        mem_ivf.append(ivf[0]["memory_mb"] if ivf else float("nan"))
    ax_mem.plot(sizes, mem_brute, marker="o", label="brute force (vectors only)")
    ax_mem.plot(sizes, mem_ivf, marker="s", linestyle="--", label="IVF (vectors + index)")
    ax_mem.set_xscale("log")
    ax_mem.set_yscale("log")
    ax_mem.set_xlabel("dataset size N (log scale)")
    ax_mem.set_ylabel("memory (MB, log scale)")
    ax_mem.set_title("Memory")
    ax_mem.grid(True, alpha=0.3, which="both")
    ax_mem.legend(loc="upper left")

    for dataset in _datasets(rows):
        xs, ys = [], []
        for n in _sizes(rows, dataset):
            ivf = _ivf(rows, dataset, n)
            if ivf:
                xs.append(n)
                ys.append(ivf[0]["build_time_s"])
        if xs:
            ax_build.plot(xs, ys, marker="o", label=f"{dataset} data")
    ax_build.set_xscale("log")
    ax_build.set_yscale("log")
    ax_build.set_xlabel("dataset size N (log scale)")
    ax_build.set_ylabel("IVF build time (s, log scale)")
    ax_build.set_title("Index construction time")
    ax_build.grid(True, alpha=0.3, which="both")
    ax_build.legend(loc="upper left")
    return _save(fig, path)


def make_all_plots(rows, out_dir, target_recall=0.95):
    if not rows:
        raise ValueError("no benchmark rows to plot")
    out_dir = os.fspath(out_dir)
    return [
        plot_recall_vs_nprobe(rows, os.path.join(out_dir, "recall_vs_nprobe.png")),
        plot_recall_vs_latency(rows, os.path.join(out_dir, "recall_vs_latency.png")),
        plot_scaling(rows, os.path.join(out_dir, "scaling.png"), target_recall),
        plot_memory_build(rows, os.path.join(out_dir, "memory_build.png")),
    ]