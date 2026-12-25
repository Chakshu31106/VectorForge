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


from vectorforge.kmeans import kmeans


@pytest.fixture
def blobs():
    rng = np.random.default_rng(7)
    true_centers = np.array([[0, 0], [50, 50], [-50, 50]], dtype=np.float32)
    data = np.vstack([c + rng.standard_normal((100, 2)) for c in true_centers])
    return data.astype(np.float32), true_centers


def test_recovers_well_separated_blobs(blobs):
    data, true_centers = blobs
    res = kmeans(data, k=3, seed=0)


    blob_labels = [set(res.labels[i * 100:(i + 1) * 100].tolist()) for i in range(3)]
    assert all(len(s) == 1 for s in blob_labels)
    assert len({next(iter(s)) for s in blob_labels}) == 3


    for tc in true_centers:
        assert np.linalg.norm(res.centers - tc, axis=1).min() < 1.0


def test_output_shapes(blobs):
    data, _ = blobs
    res = kmeans(data, k=3, seed=0)
    assert res.centers.shape == (3, 2)
    assert res.centers.dtype == np.float32
    assert res.labels.shape == (300,)
    assert res.labels.min() >= 0 and res.labels.max() < 3
    assert res.inertia >= 0 and res.n_iter >= 1


def test_k_equals_one_gives_the_mean():
    data = np.random.default_rng(1).standard_normal((200, 5)).astype(np.float32)
    res = kmeans(data, k=1, seed=0)
    assert np.allclose(res.centers[0], data.mean(axis=0), atol=1e-4)


def test_more_iterations_never_increase_inertia():
    data = np.random.default_rng(2).standard_normal((500, 8)).astype(np.float32)
    one = kmeans(data, k=10, max_iter=1, seed=3).inertia
    many = kmeans(data, k=10, max_iter=30, seed=3).inertia
    assert many <= one + 1e-3


def test_same_seed_is_reproducible():
    data = np.random.default_rng(4).standard_normal((300, 6)).astype(np.float32)
    a = kmeans(data, k=8, seed=11)
    b = kmeans(data, k=8, seed=11)
    assert np.array_equal(a.centers, b.centers)
    assert np.array_equal(a.labels, b.labels)


def test_chunk_size_does_not_change_result():
    data = np.random.default_rng(5).standard_normal((300, 6)).astype(np.float32)
    big = kmeans(data, k=8, seed=1, chunk_size=8192)
    small = kmeans(data, k=8, seed=1, chunk_size=7)
    assert np.array_equal(big.labels, small.labels)


def test_empty_clusters_do_not_produce_nan():
    data = np.vstack([np.ones((30, 3)), np.arange(15, dtype=np.float32).reshape(5, 3)])
    res = kmeans(data.astype(np.float32), k=6, seed=0)
    assert np.all(np.isfinite(res.centers))
    assert np.isfinite(res.inertia)


def test_kmeans_input_validation():
    data = np.ones((10, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        kmeans(data, k=0)
    with pytest.raises(ValueError):
        kmeans(data, k=11)
    with pytest.raises(ValueError):
        kmeans(data, k=2, max_iter=0)
    with pytest.raises(ValueError):
        kmeans(np.ones(10), k=2)