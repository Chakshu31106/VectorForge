import csv
import numpy as np
import pytest
from vectorforge.benchmark import COLUMNS, benchmark, format_table, time_queries, write_csv
from vectorforge.synthetic import make_clustered, make_random



def test_clustered_shapes_dtype_and_reproducibility():
    a_data, a_q = make_clustered(500, 16, n_queries=20, seed=1)
    b_data, b_q = make_clustered(500, 16, n_queries=20, seed=1)
    assert a_data.shape == (500, 16) and a_q.shape == (20, 16)
    assert a_data.dtype == np.float32 and a_q.dtype == np.float32
    assert np.array_equal(a_data, b_data) and np.array_equal(a_q, b_q)


def test_queries_are_not_rows_of_the_dataset():
    data, queries = make_clustered(300, 8, n_queries=10, seed=2)
    for q in queries:
        assert not np.any(np.all(data == q, axis=1))


def test_random_dataset_shapes():
    data, queries = make_random(200, 12, n_queries=5, seed=0)
    assert data.shape == (200, 12) and queries.shape == (5, 12)
    assert data.dtype == np.float32


def test_synthetic_validation():
    with pytest.raises(ValueError):
        make_clustered(0, 8)
    with pytest.raises(ValueError):
        make_clustered(10, 8, n_clusters=0)
    with pytest.raises(ValueError):
        make_random(10, 0)



def test_time_queries_runs_each_query_once_after_warmup():
    calls = []
    queries = np.arange(10, dtype=np.float32).reshape(5, 2)
    results, lat = time_queries(lambda q: calls.append(1) or "r", queries, warmup=2)
    assert len(results) == 5 and len(lat) == 5
    assert len(calls) == 5 + 2          
    assert np.all(lat >= 0)


@pytest.fixture(scope="module")
def rows():
    data, queries = make_clustered(800, 16, n_queries=30, n_clusters=10, seed=0)
    return benchmark(data, queries, metric="euclidean", k=5, nlist=10,
                     nprobes=[1, 2, 4, 10, 10, 50], dataset="test")


def test_row_structure(rows):
    assert rows[0]["algo"] == "brute"
    assert rows[0]["recall"] == 1.0
    assert all(set(r) == set(COLUMNS) for r in rows)
    assert all(r["latency_ms_mean"] > 0 and r["latency_ms_p95"] > 0 for r in rows)
    assert all(r["dataset"] == "test" and r["n"] == 800 and r["dim"] == 16 for r in rows)


def test_nprobes_are_clamped_and_deduplicated(rows):
    ivf_probes = [r["nprobe"] for r in rows if r["algo"] == "ivf"]
    assert ivf_probes == [1, 2, 4, 10]


def test_recall_is_non_decreasing_and_full_probe_is_exact(rows):
    recalls = [r["recall"] for r in rows if r["algo"] == "ivf"]
    for lower, higher in zip(recalls, recalls[1:]):
        assert lower <= higher + 1e-9
    assert all(0.0 <= r <= 1.0 for r in recalls)
    assert recalls[-1] >= 0.99


def test_default_nlist_is_reported():
    data, queries = make_clustered(400, 8, n_queries=5, seed=0)
    out = benchmark(data, queries, k=3, nprobes=[1])
    assert out[1]["nlist"] == 20         


def test_benchmark_validation():
    data, queries = make_random(50, 8, n_queries=3)
    with pytest.raises(ValueError):
        benchmark(data, queries[:, :4])
    with pytest.raises(ValueError):
        benchmark(data, queries, k=0)
    with pytest.raises(ValueError):
        benchmark(data, queries, nprobes=[])
    with pytest.raises(ValueError):
        benchmark(data, queries, nprobes=[0])
    with pytest.raises(ValueError):
        benchmark(data[:0], queries)
    with pytest.raises(ValueError):
        benchmark(data.ravel(), queries)



def test_csv_round_trip(rows, tmp_path):
    path = tmp_path / "nested" / "out.csv"
    write_csv(rows, path)
    with open(path, newline="", encoding="utf-8") as f:
        loaded = list(csv.DictReader(f))
    assert list(loaded[0].keys()) == COLUMNS
    assert len(loaded) == len(rows)
    assert float(loaded[0]["recall"]) == 1.0


def test_format_table_has_a_line_per_row(rows):
    table = format_table(rows)
    assert len(table.splitlines()) == len(rows) + 2
    assert "brute" in table and "ivf" in table


from vectorforge.benchmark import MB
def test_brute_force_row_has_no_build_cost_and_speedup_one(rows):
    bf = rows[0]
    assert bf["build_time_s"] == 0.0
    assert bf["index_mb"] == 0.0
    assert bf["speedup"] == pytest.approx(1.0)


def test_brute_force_memory_is_just_the_vectors(rows):
    assert rows[0]["memory_mb"] == pytest.approx(800 * 16 * 4 / MB)


def test_ivf_rows_share_one_build_time_and_memory(rows):
    ivf_rows = [r for r in rows if r["algo"] == "ivf"]
    assert all(r["build_time_s"] > 0 for r in ivf_rows)
    assert len({r["build_time_s"] for r in ivf_rows}) == 1
    assert len({r["memory_mb"] for r in ivf_rows}) == 1


def test_ivf_index_memory_matches_the_arrays(rows):
    expected = 10 * 16 * 4 + 800 * 8 + 11 * 8
    ivf_row = next(r for r in rows if r["algo"] == "ivf")
    assert ivf_row["index_mb"] == pytest.approx(expected / MB)
    assert ivf_row["memory_mb"] == pytest.approx(rows[0]["memory_mb"] + expected / MB)


def test_speedup_is_brute_latency_over_row_latency(rows):
    bf_ms = rows[0]["latency_ms_mean"]
    for r in rows:
        assert r["speedup"] == pytest.approx(bf_ms / r["latency_ms_mean"])



from vectorforge.benchmark import environment_info, run_suite


def test_time_queries_with_repeats_runs_every_pass():
    calls = []
    queries = np.arange(10, dtype=np.float32).reshape(5, 2)
    results, lat = time_queries(lambda q: calls.append(1) or "r", queries,
                                warmup=1, repeats=3)
    assert len(results) == 5 and len(lat) == 5
    assert len(calls) == 5 * 3 + 1    
    assert np.all(lat >= 0)


def test_time_queries_rejects_bad_repeats():
    with pytest.raises(ValueError):
        time_queries(lambda q: None, np.ones((3, 2)), repeats=0)


def test_benchmark_with_repeats_gives_valid_rows():
    data, queries = make_clustered(500, 8, n_queries=10, n_clusters=8, seed=0)
    out = benchmark(data, queries, k=3, nlist=8, nprobes=[1, 8], repeats=3)
    assert out[0]["recall"] == 1.0
    assert out[-1]["recall"] >= 0.99
    assert all(r["latency_ms_mean"] > 0 for r in out)
    with pytest.raises(ValueError):
        benchmark(data, queries, repeats=0)


def test_run_suite_covers_every_dataset_and_size():
    messages = []
    rows = run_suite([200, 400], datasets=["clustered", "random"], dim=8,
                     n_queries=10, k=3, nprobes=[1, 4], repeats=1,
                     progress=messages.append)
    assert len(messages) == 4              
    assert {r["dataset"] for r in rows} == {"clustered", "random"}
    assert {r["n"] for r in rows} == {200, 400}
    assert len(rows) == 4 * 3                      
    assert all(r["dim"] == 8 for r in rows)


def test_run_suite_validation():
    with pytest.raises(ValueError):
        run_suite([])
    with pytest.raises(ValueError):
        run_suite([100], datasets=["gaussian"])
    with pytest.raises(ValueError):
        run_suite([100], datasets=[])


def test_environment_info_has_the_expected_keys():
    info = environment_info()
    assert {"python", "numpy", "platform", "machine", "cpu_count"} <= set(info)
    assert info["numpy"] == np.__version__