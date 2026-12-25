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