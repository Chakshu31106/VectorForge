import numpy as np
import pytest

from vectorforge.ivf import IVFIndex
from vectorforge.store import VectorStore


def make_store(n=600, dim=8, seed=0):
    s = VectorStore(dim=dim)
    data = np.random.default_rng(seed).standard_normal((n, dim))
    s.add_batch(None, data)
    return s


def test_every_row_appears_exactly_once():
    s = make_store()
    idx = IVFIndex(s, "euclidean", nlist=10, seed=0).build()
    all_rows = np.concatenate([idx.list_rows(c) for c in range(10)])
    assert sorted(all_rows.tolist()) == list(range(600))


def test_list_sizes_sum_to_n():
    idx = IVFIndex(make_store(), "euclidean", nlist=12, seed=0).build()
    assert idx.list_sizes().sum() == 600
    assert len(idx.list_sizes()) == 12


def test_default_nlist_is_about_sqrt_n():
    idx = IVFIndex(make_store(n=400), "euclidean", seed=0).build()
    assert idx.centers.shape[0] == 20


def test_nlist_is_capped_at_n():
    idx = IVFIndex(make_store(n=5), "euclidean", nlist=50, seed=0).build()
    assert idx.centers.shape[0] == 5


def test_rows_are_in_their_nearest_cluster():
    s = make_store()
    idx = IVFIndex(s, "euclidean", nlist=8, seed=1).build()
    for c in range(8):
        for row in idx.list_rows(c)[:20]:
            d = ((idx.centers - s.vectors[row]) ** 2).sum(axis=1)
            assert d.argmin() == c


def test_cosine_clusters_by_direction():
    s = VectorStore(dim=2)
    rng = np.random.default_rng(3)
    east = np.array([1.0, 0.0]) * rng.uniform(1, 100, (50, 1))
    north = np.array([0.0, 1.0]) * rng.uniform(1, 100, (50, 1))
    s.add_batch(None, np.vstack([east, north]) + rng.standard_normal((100, 2)) * 0.01)
    idx = IVFIndex(s, "cosine", nlist=2, seed=0).build()
    sizes = sorted(idx.list_sizes().tolist())
    assert sizes == [50, 50]  


def test_train_size_still_assigns_every_vector():
    s = make_store(n=1000)
    idx = IVFIndex(s, "euclidean", nlist=10, train_size=200, seed=0).build()
    assert idx.list_sizes().sum() == 1000


def test_same_seed_is_reproducible():
    s = make_store()
    a = IVFIndex(s, "euclidean", nlist=10, seed=5).build()
    b = IVFIndex(s, "euclidean", nlist=10, seed=5).build()
    assert np.array_equal(a.centers, b.centers)
    assert np.array_equal(a._list_rows, b._list_rows)


def test_memory_bytes_counts_index_structures():
    idx = IVFIndex(make_store(), "euclidean", nlist=10, seed=0).build()
    assert idx.memory_bytes() == (idx.centers.nbytes + idx._list_rows.nbytes
                                  + idx._list_offsets.nbytes)


def test_errors():
    with pytest.raises(ValueError):
        IVFIndex(make_store(), nlist=0)
    with pytest.raises(ValueError):
        IVFIndex(make_store(), train_size=0)
    with pytest.raises(ValueError):
        IVFIndex(VectorStore(dim=4)).build()
    with pytest.raises(RuntimeError):
        IVFIndex(make_store()).list_sizes()
    assert IVFIndex(make_store()).is_built is False



from vectorforge.brute_force import BruteForceIndex


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "dot"])
def test_nprobe_equal_to_nlist_matches_brute_force(metric):
    s = make_store(n=600, dim=8, seed=1)
    ivf = IVFIndex(s, metric, nlist=10, seed=0).build()
    bf = BruteForceIndex(s, metric)
    queries = np.random.default_rng(9).standard_normal((10, 8))

    for q in queries:
        approx = ivf.search(q, k=10, nprobe=10)
        exact = bf.search(q, k=10)
        assert [i for i, _ in approx] == [i for i, _ in exact]
        assert [x for _, x in approx] == pytest.approx([x for _, x in exact], abs=1e-4)


def test_nprobe_larger_than_nlist_is_clamped():
    s = make_store(n=300)
    ivf = IVFIndex(s, "euclidean", nlist=6, seed=0).build()
    q = np.ones(8)
    assert ivf.search(q, k=5, nprobe=1000) == ivf.search(q, k=5, nprobe=6)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_stored_vector_is_found_with_nprobe_one(metric):
    s = make_store(n=500)
    ivf = IVFIndex(s, metric, nlist=10, seed=0).build()
    for row in [0, 17, 123, 499]:
        result = ivf.search(s.vectors[row], k=1, nprobe=1)
        assert result[0][0] == s.id_of(row)


def test_results_are_sorted_best_first():
    s = make_store()
    q = np.random.default_rng(2).standard_normal(8)

    dists = [d for _, d in IVFIndex(s, "euclidean", nlist=10, seed=0).build().search(q, k=15, nprobe=3)]
    assert dists == sorted(dists)

    sims = [x for _, x in IVFIndex(s, "cosine", nlist=10, seed=0).build().search(q, k=15, nprobe=3)]
    assert sims == sorted(sims, reverse=True)


def test_recall_grows_with_nprobe():
    s = make_store(n=2000, dim=16, seed=3)
    ivf = IVFIndex(s, "euclidean", nlist=40, seed=0).build()
    bf = BruteForceIndex(s, "euclidean")
    queries = np.random.default_rng(4).standard_normal((30, 16))

    def recall(nprobe):
        total = 0.0
        for q in queries:
            exact = {i for i, _ in bf.search(q, k=10)}
            approx = {i for i, _ in ivf.search(q, k=10, nprobe=nprobe)}
            total += len(exact & approx) / 10
        return total / len(queries)

    r1, r8, r40 = recall(1), recall(8), recall(40)
    assert r1 <= r8 <= r40
    assert r40 == pytest.approx(1.0)
    assert r1 < r40  

def test_k_larger_than_candidates_returns_fewer_results():
    s = make_store(n=50)
    ivf = IVFIndex(s, "euclidean", nlist=5, seed=0).build()
    assert len(ivf.search(np.ones(8), k=1000, nprobe=5)) == 50
    one_cluster = ivf.search(np.ones(8), k=1000, nprobe=1)
    assert 0 < len(one_cluster) < 50

def test_search_batch_matches_single_search():
    s = make_store()
    ivf = IVFIndex(s, "cosine", nlist=10, seed=0).build()
    queries = np.random.default_rng(6).standard_normal((5, 8))
    batch = ivf.search_batch(queries, k=5, nprobe=3)
    for q, res in zip(queries, batch):
        assert res == ivf.search(q, k=5, nprobe=3)


def test_search_errors():
    s = make_store()
    ivf = IVFIndex(s, "euclidean", nlist=10, seed=0)
    with pytest.raises(RuntimeError):
        ivf.search(np.ones(8))               # not built yet
    ivf.build()
    with pytest.raises(ValueError):
        ivf.search(np.ones(8), k=0)
    with pytest.raises(ValueError):
        ivf.search(np.ones(8), nprobe=0)
    with pytest.raises(ValueError):
        ivf.search(np.ones((2, 8)))
    with pytest.raises(ValueError):
        ivf.search(np.ones(5))              
    with pytest.raises(ValueError):
        ivf.search_batch(np.ones(8))