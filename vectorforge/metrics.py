
from dataclasses import dataclass
from typing import Callable

import numpy as np

EPS = 1e-12 

def _prepare(queries, vectors):
   
    q = np.asarray(queries, dtype=np.float32)
    v = np.asarray(vectors, dtype=np.float32)

    single = q.ndim == 1
    if single:
        q = q[None, :]
    if v.ndim == 1:
        v = v[None, :]

    if q.ndim != 2 or v.ndim != 2:
        raise ValueError("queries must be 1-D or 2-D and vectors must be 2-D")
    if q.shape[1] != v.shape[1]:
        raise ValueError(f"dimension mismatch: queries {q.shape[1]} vs vectors {v.shape[1]}")

    return q, v, single


def _norms(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def dot_product(queries, vectors):
    q, v, single = _prepare(queries, vectors)
    out = q @ v.T
    return out[0] if single else out


def cosine_similarity(queries, vectors):
    q, v, single = _prepare(queries, vectors)
    dots = q @ v.T
    denom = _norms(q)[:, None] * _norms(v)[None, :]
    out = dots / np.maximum(denom, EPS)
    return out[0] if single else out


def euclidean_squared(queries, vectors):
    q, v, single = _prepare(queries, vectors)
    q_sq = np.einsum("ij,ij->i", q, q)[:, None]
    v_sq = np.einsum("ij,ij->i", v, v)[None, :]
    out = q_sq + v_sq - 2.0 * (q @ v.T)
    out = np.maximum(out, 0.0)  
    return out[0] if single else out


def euclidean_distance(queries, vectors):
    return np.sqrt(euclidean_squared(queries, vectors))


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable
    higher_is_better: bool


METRICS = {
    "cosine": Metric("cosine", cosine_similarity, True),
    "euclidean": Metric("euclidean", euclidean_distance, False),
    "dot": Metric("dot", dot_product, True),
}


def get_metric(name: str) -> Metric:
    try:
        return METRICS[name]
    except KeyError:
        raise KeyError(f"unknown metric '{name}'. Choose from {list(METRICS)}") from None