import os
import pytest
from vectorforge.benchmark import run_suite, write_csv
from vectorforge.plotting import (best_ivf_at_recall, load_rows, make_all_plots,
                                  plot_memory_build, plot_recall_vs_latency,
                                  plot_recall_vs_nprobe, plot_scaling)


@pytest.fixture(scope="module")
def rows():
    return run_suite([200, 400], datasets=["clustered", "random"], dim=8,
                     n_queries=10, k=3, nprobes=[1, 4, 16], repeats=1)


def fake_row(algo, dataset, n, nprobe, recall, latency):
    return {"algo": algo, "dataset": dataset, "n": n, "nprobe": nprobe,
            "recall": recall, "latency_ms_mean": latency}



def test_load_rows_restores_types(rows, tmp_path):
    path = tmp_path / "r.csv"
    write_csv(rows, path)
    loaded = load_rows(path)
    assert len(loaded) == len(rows)
    first = loaded[0]
    assert isinstance(first["n"], int) and isinstance(first["nprobe"], int)
    assert isinstance(first["recall"], float)
    assert isinstance(first["dataset"], str) and first["algo"] == "brute"
    assert first["recall"] == 1.0


def test_load_rows_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    write_csv([], path)      
    with pytest.raises(ValueError):
        load_rows(path)



def test_best_ivf_picks_fastest_row_that_meets_target():
    rows = [
        fake_row("ivf", "c", 100, 1, 0.80, 0.1),
        fake_row("ivf", "c", 100, 4, 0.96, 0.3),
        fake_row("ivf", "c", 100, 8, 0.99, 0.5),
        fake_row("ivf", "c", 100, 2, 0.95, 0.2),
        fake_row("brute", "c", 100, 0, 1.0, 1.0),
    ]
    assert best_ivf_at_recall(rows, "c", 100, 0.95)["nprobe"] == 2
    assert best_ivf_at_recall(rows, "c", 100, 0.99)["nprobe"] == 8


def test_best_ivf_returns_none_when_target_not_reached():
    rows = [fake_row("ivf", "r", 100, 1, 0.2, 0.1), fake_row("ivf", "r", 100, 8, 0.6, 0.4)]
    assert best_ivf_at_recall(rows, "r", 100, 0.95) is None
    assert best_ivf_at_recall(rows, "other", 100, 0.5) is None  
    assert best_ivf_at_recall(rows, "r", 999, 0.5) is None    


def test_best_ivf_never_returns_brute_force():
    rows = [fake_row("brute", "c", 100, 0, 1.0, 0.01)]
    assert best_ivf_at_recall(rows, "c", 100, 0.5) is None




@pytest.mark.parametrize("plot", [plot_recall_vs_nprobe, plot_recall_vs_latency,
                                  plot_memory_build])
def test_each_plot_writes_a_nonempty_png(rows, tmp_path, plot):
    out = plot(rows, tmp_path / "sub" / "fig.png")
    assert os.path.getsize(out) > 1000
    with open(out, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_scaling_plot_works_with_and_without_reachable_target(rows, tmp_path):
    reachable = plot_scaling(rows, tmp_path / "a.png", target_recall=0.0)
    unreachable = plot_scaling(rows, tmp_path / "b.png", target_recall=1.1)
    assert os.path.getsize(reachable) > 1000
    assert os.path.getsize(unreachable) > 1000


def test_make_all_plots_creates_four_files(rows, tmp_path):
    paths = make_all_plots(rows, tmp_path / "plots")
    assert sorted(os.path.basename(p) for p in paths) == [
        "memory_build.png", "recall_vs_latency.png", "recall_vs_nprobe.png", "scaling.png"]
    assert all(os.path.getsize(p) > 1000 for p in paths)


def test_single_dataset_still_plots(rows, tmp_path):
    only_clustered = [r for r in rows if r["dataset"] == "clustered"]
    paths = make_all_plots(only_clustered, tmp_path)
    assert all(os.path.getsize(p) > 1000 for p in paths)


def test_make_all_plots_rejects_empty_rows(tmp_path):
    with pytest.raises(ValueError):
        make_all_plots([], tmp_path)