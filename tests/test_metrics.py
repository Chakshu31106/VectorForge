import numpy as np
import pytest

import vectorforge
from vectorforge.metrics import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    euclidean_squared,
    get_metric,
)

rng = np.random.default_rng(0)
Q = rng.standard_normal((5, 16)).astype(np.float32)
V = rng.standard_normal((40, 16)).astype(np.float32)


def naive_dot(q, v):
    return sum(float(a) * float(b) for a, b in zip(q, v))


def naive_cos(q, v):
    return naive_dot(q, v) / (naive_dot(q, q) ** 0.5 * naive_dot(v, v) ** 0.5)


def naive_l2(q, v):
    return sum((float(a) - float(b)) ** 2 for a, b in zip(q, v)) ** 0.5


def test_setup_works():
    assert vectorforge.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "fn, naive",
    [(dot_product, naive_dot), (cosine_similarity, naive_cos), (euclidean_distance, naive_l2)],
)
def test_matches_naive_loop(fn, naive):
    out = fn(Q, V)
    assert out.shape == (5, 40)
    for i in range(5):
        for j in range(40):
            assert out[i, j] == pytest.approx(naive(Q[i], V[j]), abs=1e-3)


def test_single_query_returns_1d():
    assert dot_product(Q[0], V).shape == (40,)
    assert cosine_similarity(Q[0], V).shape == (40,)
    assert euclidean_distance(Q[0], V).shape == (40,)


def test_cosine_range_and_self_similarity():
    out = cosine_similarity(V, V)
    assert np.all(out <= 1.0 + 1e-5) and np.all(out >= -1.0 - 1e-5)
    assert np.allclose(np.diag(out), 1.0, atol=1e-5)


def test_euclidean_self_distance_is_zero():
    assert np.allclose(np.diag(euclidean_distance(V, V)), 0.0, atol=1e-2)


def test_euclidean_squared_is_square_of_distance():
    assert np.allclose(euclidean_squared(Q, V), euclidean_distance(Q, V) ** 2, atol=1e-3)


def test_zero_vector_cosine_does_not_crash():
    zero = np.zeros((1, 16), dtype=np.float32)
    out = cosine_similarity(zero, V)
    assert np.all(np.isfinite(out))


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        dot_product(np.ones(8), V)


def test_metric_registry():
    assert get_metric("cosine").higher_is_better is True
    assert get_metric("euclidean").higher_is_better is False
    with pytest.raises(KeyError):
        get_metric("manhattan")