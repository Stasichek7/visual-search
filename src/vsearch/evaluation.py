"""Retrieval quality: a result is relevant when it has the class of the query."""

from __future__ import annotations

import numpy as np

from vsearch.hnsw import exact_search


def precision_at_k(
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    queries: np.ndarray,
    query_labels: np.ndarray,
    k: int = 10,
) -> float:
    """Mean share of the k nearest gallery images that share the query's class."""
    hits = 0
    for start in range(0, len(queries), 1000):
        nearest = exact_search(gallery, queries[start : start + 1000], k)
        hits += (gallery_labels[nearest] == query_labels[start : start + 1000, None]).sum()
    return float(hits / (len(queries) * k))


class PixelPCA:
    """Baseline: centred pixels projected on the top principal components."""

    def __init__(self, images: np.ndarray, dim: int):
        flat = images.reshape(len(images), -1)
        self.mean = flat.mean(axis=0)
        centred = flat - self.mean
        _, vectors = np.linalg.eigh(centred.T @ centred)
        self.components = vectors[:, ::-1][:, :dim]

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return normalise((images.reshape(len(images), -1) - self.mean) @ self.components)


def normalise(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
