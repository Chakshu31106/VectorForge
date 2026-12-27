import numpy as np
import pytest

from vectorforge.brute_force import BruteForceIndex
from vectorforge.evaluation import mean_recall_at_k, recall_at_k
from vectorforge.ivf import IVFIndex
from vectorforge.store import VectorStore


def make_blobs(n, dim, n_blobs, seed):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_blobs, dim)) * 10
    labels = rng.integers(n_blobs, size=n)
    data = centers[labels] + rng.standard_normal((n, dim))
    return data.astype(np.float32), centers


def test_recall_perfect_and_zero():
    exact = [("a", 0), ("b", 0), ("c", 0)]
    assert recall_at_k(exact, [("c", 0), ("a", 0), ("b", 0)], k=3) == 1.0 
    assert recall_at_k(exact, [("x", 0), ("y", 0), ("z", 0)], k=3) == 0.0


def test_recall_partial():
    exact = [("a", 0), ("b", 0), ("c", 0), ("d", 0)]
    approx = [("a", 0), ("x", 0), ("c", 0), ("y", 0)]
    assert recall_at_k(exact, approx, k=4) == 0.5


def test_recall_approx_shorter_than_k():
    exact = [("a", 0), ("b", 0)]
    assert recall_at_k(exact, [("a", 0)], k=2) == 0.5
    assert recall_at_k(exact, [], k=2) == 0.0


def test_recall_exact_shorter_than_k():
    exact = [("a", 0), ("b", 0)]                    
    assert recall_at_k(exact, [("b", 0), ("a", 0)], k=10) == 1.0


def test_recall_ignores_results_beyond_k():
    exact = [("a", 0), ("b", 0), ("c", 0)]
    approx = [("a", 0), ("b", 0), ("z", 0), ("c", 0)] 
    assert recall_at_k(exact, approx, k=3) == pytest.approx(2 / 3)


def test_recall_empty_exact_and_bad_k():
    assert recall_at_k([], [], k=5) == 1.0
    with pytest.raises(ValueError):
        recall_at_k([("a", 0)], [("a", 0)], k=0)


def test_mean_recall():
    exact = [[("a", 0), ("b", 0)], [("c", 0), ("d", 0)]]
    approx = [[("a", 0), ("b", 0)], [("c", 0), ("x", 0)]]
    assert mean_recall_at_k(exact, approx, k=2) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        mean_recall_at_k(exact, approx[:1], k=2)
    with pytest.raises(ValueError):
        mean_recall_at_k([], [], k=2)


@pytest.fixture(scope="module", params=["euclidean", "cosine"])
def setup(request):
    metric = request.param
    data, centers = make_blobs(n=3000, dim=16, n_blobs=20, seed=0)
    store = VectorStore(dim=16)
    store.add_batch(None, data)

    rng = np.random.default_rng(1)
    q_labels = rng.integers(len(centers), size=40)
    queries = (centers[q_labels] + rng.standard_normal((40, 16))).astype(np.float32)

    bf = BruteForceIndex(store, metric)
    exact = bf.search_batch(queries, k=10)
    ivf = IVFIndex(store, metric, nlist=20, seed=0).build()
    return ivf, queries, exact


def recall_for(ivf, queries, exact, nprobe):
    approx = ivf.search_batch(queries, k=10, nprobe=nprobe)
    return mean_recall_at_k(exact, approx, k=10)


def test_full_probe_gives_perfect_recall(setup):
    ivf, queries, exact = setup
    assert recall_for(ivf, queries, exact, nprobe=20) == pytest.approx(1.0)


def test_modest_probe_gives_high_recall_on_clustered_data(setup):
    ivf, queries, exact = setup
    assert recall_for(ivf, queries, exact, nprobe=4) >= 0.9


def test_recall_never_decreases_with_nprobe(setup):
    ivf, queries, exact = setup
    recalls = [recall_for(ivf, queries, exact, p) for p in (1, 2, 4, 8, 20)]
    for lower, higher in zip(recalls, recalls[1:]):
        assert lower <= higher + 1e-9


def test_probing_one_cluster_is_never_better_than_full_probe(setup):
    ivf, queries, exact = setup
    assert recall_for(ivf, queries, exact, 1) <= recall_for(ivf, queries, exact, 20)