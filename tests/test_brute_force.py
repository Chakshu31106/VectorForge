import numpy as np
import pytest

from vectorforge.brute_force import BruteForceIndex
from vectorforge.store import VectorStore


@pytest.fixture
def store():
    rng = np.random.default_rng(42)
    s = VectorStore(dim=16)
    s.add_batch([f"v{i}" for i in range(200)], rng.standard_normal((200, 16)))
    return s


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "dot"])
def test_matches_full_sort(store, metric):
    index = BruteForceIndex(store, metric)
    query = np.random.default_rng(1).standard_normal(16)

    scores = index.metric.fn(query, store.vectors)
    order = np.argsort(-scores if index.metric.higher_is_better else scores)
    expected = [store.id_of(int(r)) for r in order[:10]]

    result = index.search(query, k=10)
    assert [id_ for id_, _ in result] == expected


def test_results_are_sorted_best_first(store):
    result = BruteForceIndex(store, "euclidean").search(np.zeros(16) + 0.1, k=20)
    dists = [d for _, d in result]
    assert dists == sorted(dists)

    result = BruteForceIndex(store, "cosine").search(np.zeros(16) + 0.1, k=20)
    sims = [s for _, s in result]
    assert sims == sorted(sims, reverse=True)


def test_stored_vector_is_its_own_nearest_neighbour(store):
    query = store.get("v7")
    assert BruteForceIndex(store, "cosine").search(query, k=1)[0][0] == "v7"
    assert BruteForceIndex(store, "euclidean").search(query, k=1)[0][0] == "v7"


def test_k_larger_than_n_returns_everything(store):
    assert len(BruteForceIndex(store).search(np.ones(16), k=1000)) == 200


def test_empty_store_returns_empty_list():
    assert BruteForceIndex(VectorStore(dim=4)).search(np.ones(4), k=5) == []


def test_invalid_k_raises(store):
    with pytest.raises(ValueError):
        BruteForceIndex(store).search(np.ones(16), k=0)


def test_wrong_query_dimension_raises(store):
    with pytest.raises(ValueError):
        BruteForceIndex(store).search(np.ones(8), k=3)


def test_query_must_be_1d(store):
    with pytest.raises(ValueError):
        BruteForceIndex(store).search(np.ones((2, 16)), k=3)


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "dot"])
def test_batch_matches_single_queries(store, metric):
    index = BruteForceIndex(store, metric)
    queries = np.random.default_rng(5).standard_normal((12, 16))

    batch = index.search_batch(queries, k=7)
    assert len(batch) == 12
    for q, result in zip(queries, batch):
        single = index.search(q, k=7)
        assert [i for i, _ in result] == [i for i, _ in single]
        assert [s for _, s in result] == pytest.approx([s for _, s in single], abs=1e-4)


def test_chunking_does_not_change_results(store):
    index = BruteForceIndex(store, "cosine")
    queries = np.random.default_rng(6).standard_normal((10, 16))
    big = index.search_batch(queries, k=5, chunk_size=128)
    small = index.search_batch(queries, k=5, chunk_size=3)
    assert [[i for i, _ in r] for r in big] == [[i for i, _ in r] for r in small]


def test_batch_k_larger_than_n(store):
    out = BruteForceIndex(store).search_batch(np.ones((2, 16)), k=1000)
    assert [len(r) for r in out] == [200, 200]


def test_batch_empty_store():
    out = BruteForceIndex(VectorStore(dim=4)).search_batch(np.ones((3, 4)), k=5)
    assert out == [[], [], []]


def test_batch_rejects_1d_queries_and_bad_args(store):
    index = BruteForceIndex(store)
    with pytest.raises(ValueError):
        index.search_batch(np.ones(16), k=3)
    with pytest.raises(ValueError):
        index.search_batch(np.ones((2, 16)), k=0)
    with pytest.raises(ValueError):
        index.search_batch(np.ones((2, 16)), k=3, chunk_size=0)
    with pytest.raises(ValueError):
        index.search_batch(np.ones((2, 8)), k=3)


def test_duplicate_vectors_are_both_returned():
    s = VectorStore(dim=2)
    s.add_batch(["a", "b", "c"], np.array([[1, 0], [1, 0], [0, 1]]))
    ids = {i for i, _ in BruteForceIndex(s, "cosine").search([1, 0], k=2)}
    assert ids == {"a", "b"}