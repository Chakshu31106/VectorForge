import numpy as np
import pytest

from vectorforge.kmeans import kmeans_plusplus_init


@pytest.fixture
def data():
    return np.random.default_rng(0).standard_normal((300, 8)).astype(np.float32)


def test_output_shape_and_dtype(data):
    centers = kmeans_plusplus_init(data, k=10, seed=1)
    assert centers.shape == (10, 8)
    assert centers.dtype == np.float32


def test_centers_are_actual_data_points(data):
    centers = kmeans_plusplus_init(data, k=10, seed=1)
    for c in centers:
        assert np.any(np.all(data == c, axis=1))


def test_same_seed_gives_same_centers(data):
    a = kmeans_plusplus_init(data, k=7, seed=42)
    b = kmeans_plusplus_init(data, k=7, seed=42)
    assert np.array_equal(a, b)


def test_different_seeds_usually_differ(data):
    a = kmeans_plusplus_init(data, k=7, seed=1)
    b = kmeans_plusplus_init(data, k=7, seed=2)
    assert not np.array_equal(a, b)


def test_k_equals_n_returns_all_distinct_points():
    data = np.arange(20, dtype=np.float32).reshape(10, 2)
    centers = kmeans_plusplus_init(data, k=10, seed=0)
    assert len({tuple(c) for c in centers}) == 10


def test_identical_points_do_not_crash():
    data = np.ones((50, 4), dtype=np.float32)
    centers = kmeans_plusplus_init(data, k=5, seed=0)
    assert centers.shape == (5, 4)


def test_spreads_centers_across_separated_clusters():
    rng = np.random.default_rng(3)
    left = rng.standard_normal((100, 2)).astype(np.float32) * 0.1
    right = rng.standard_normal((100, 2)).astype(np.float32) * 0.1 + 1000.0
    data = np.vstack([left, right])
    for seed in range(20):
        centers = kmeans_plusplus_init(data, k=2, seed=seed)
        assert (centers[:, 0] > 500).sum() == 1 


def test_input_validation(data):
    with pytest.raises(ValueError):
        kmeans_plusplus_init(data, k=0)
    with pytest.raises(ValueError):
        kmeans_plusplus_init(data, k=1000)
    with pytest.raises(ValueError):
        kmeans_plusplus_init(np.ones(10), k=2)