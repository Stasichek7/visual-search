"""Hierarchical Navigable Small World index (Malkov and Yashunin, 2016) in NumPy.

Vectors are compared by inner product, so normalise them first to search by cosine.
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np


class HNSW:
    """Approximate nearest-neighbour graph with incremental inserts and deletes.

    m: links created per node (upper layers keep m, the bottom layer 2m).
    ef_construction: candidate list size while inserting.
    """

    def __init__(self, dim: int, *, m: int = 12, ef_construction: int = 100, seed: int = 0):
        if m < 2:
            raise ValueError("m must be at least 2")
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.links: list[list[list[int]]] = []  # links[node][layer] -> neighbour ids
        self.deleted: set[int] = set()
        self.entry: int | None = None
        self.n_distances = 0  # comparisons made so far, for benchmarks
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size - len(self.deleted)

    def add(self, vectors: np.ndarray) -> np.ndarray:
        """Insert vectors [n, dim] and return their ids."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape [n, {self.dim}], got {vectors.shape}")
        ids = np.arange(self._size, self._size + len(vectors))
        needed = self._size + len(vectors)
        if needed > len(self.vectors):
            grown = np.empty((max(needed, 2 * len(self.vectors)), self.dim), dtype=np.float32)
            grown[: self._size] = self.vectors[: self._size]
            self.vectors = grown
        for vector in vectors:
            self._insert(vector)
        return ids

    def delete(self, node: int) -> None:
        """Hide a node from results. It stays in the graph, so paths through it survive."""
        if not 0 <= node < self._size or node in self.deleted:
            raise KeyError(node)
        self.deleted.add(node)

    def search(self, query: np.ndarray, k: int, *, ef: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Ids and similarities of about the k most similar vectors, best first."""
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dim,):
            raise ValueError(f"expected shape [{self.dim}], got {query.shape}")
        if self.entry is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        nearest = self._descend(query, to_layer=0)
        # Deleted nodes take up room in the candidate list, so widen it by their share.
        ef = max(ef, k)
        ef = math.ceil(ef * self._size / max(1, len(self)))
        found = [
            (similarity, node)
            for similarity, node in self._search_layer(query, [nearest], ef, layer=0)
            if node not in self.deleted
        ][:k]
        return (
            np.array([node for _, node in found], dtype=np.int64),
            np.array([similarity for similarity, _ in found], dtype=np.float32),
        )

    def _similarity(self, query: np.ndarray, nodes: list[int]) -> list[float]:
        self.n_distances += len(nodes)
        return (self.vectors[nodes] @ query).tolist()

    def _insert(self, vector: np.ndarray) -> None:
        node = self._size
        self.vectors[node] = vector
        self._size += 1
        top = int(-math.log(1.0 - self._rng.random()) / math.log(self.m))
        self.links.append([[] for _ in range(top + 1)])
        if self.entry is None:
            self.entry = node
            return

        entry_top = len(self.links[self.entry]) - 1
        entries = [self._descend(vector, to_layer=min(top, entry_top))]
        for layer in range(min(top, entry_top), -1, -1):
            candidates = self._search_layer(vector, entries, self.ef_construction, layer)
            neighbours = self._select(candidates, self.m)
            self.links[node][layer] = neighbours
            limit = self.m if layer else 2 * self.m
            for neighbour in neighbours:
                back = self.links[neighbour][layer]
                back.append(node)
                if len(back) > limit:
                    ranked = zip(self._similarity(self.vectors[neighbour], back), back, strict=True)
                    self.links[neighbour][layer] = self._select(sorted(ranked, reverse=True), limit)
            entries = [node for _, node in candidates]
        if top > entry_top:
            self.entry = node

    def _descend(self, query: np.ndarray, to_layer: int) -> int:
        """Greedy walk from the entry point down to just above ``to_layer``."""
        current = self.entry
        best = self._similarity(query, [current])[0]
        for layer in range(len(self.links[current]) - 1, to_layer, -1):
            improved = True
            while improved:
                improved = False
                neighbours = self.links[current][layer]
                if not neighbours:
                    break
                similarities = self._similarity(query, neighbours)
                index = max(range(len(neighbours)), key=similarities.__getitem__)
                if similarities[index] > best:
                    best, current, improved = similarities[index], neighbours[index], True
        return current

    def _search_layer(
        self, query: np.ndarray, entries: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first search; returns up to ef (similarity, node) pairs, best first."""
        visited = set(entries)
        scored = list(zip(self._similarity(query, entries), entries, strict=True))
        frontier = [(-similarity, node) for similarity, node in scored]  # max-heap
        heapq.heapify(frontier)
        results = heapq.nlargest(ef, scored)  # min-heap on similarity
        heapq.heapify(results)
        while frontier:
            similarity, node = heapq.heappop(frontier)
            if len(results) >= ef and -similarity < results[0][0]:
                break
            fresh = [n for n in self.links[node][layer] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for value, neighbour in zip(self._similarity(query, fresh), fresh, strict=True):
                if len(results) < ef:
                    heapq.heappush(results, (value, neighbour))
                elif value > results[0][0]:
                    heapq.heapreplace(results, (value, neighbour))
                else:
                    continue
                heapq.heappush(frontier, (-value, neighbour))
        return sorted(results, reverse=True)

    def _select(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        """Diversity heuristic: skip a candidate closer to a chosen link than to the node.

        This keeps a few long links between clusters, without which clustered data
        falls apart into disconnected islands.
        """
        if len(candidates) <= limit:
            return [node for _, node in candidates]
        nodes = [node for _, node in candidates]
        vectors = self.vectors[nodes]
        between = vectors @ vectors.T
        chosen: list[int] = []
        for i, (similarity, _) in enumerate(candidates):
            if not chosen or similarity > between[i, chosen].max():
                chosen.append(i)
                if len(chosen) == limit:
                    break
        return [nodes[i] for i in chosen]

    def save(self, path: Path) -> None:
        """Flatten the nested adjacency lists into three arrays."""
        layers = [len(node_links) for node_links in self.links]
        lengths = [len(layer) for node_links in self.links for layer in node_links]
        flat = [n for node_links in self.links for layer in node_links for n in layer]
        np.savez_compressed(
            path,
            vectors=self.vectors[: self._size],
            layers=np.array(layers, dtype=np.int32),
            lengths=np.array(lengths, dtype=np.int32),
            flat=np.array(flat, dtype=np.int32),
            deleted=np.array(sorted(self.deleted), dtype=np.int64),
            params=np.array(
                [self.m, self.ef_construction, -1 if self.entry is None else self.entry]
            ),
        )

    @classmethod
    def load(cls, path: Path, seed: int = 0) -> HNSW:
        with np.load(path) as data:
            m, ef_construction, entry = data["params"].tolist()
            vectors = data["vectors"]
            index = cls(vectors.shape[1], m=m, ef_construction=ef_construction, seed=seed)
            index.vectors = vectors
            index._size = len(vectors)
            index.entry = None if entry < 0 else entry
            index.deleted = set(data["deleted"].tolist())
            ends = np.cumsum(data["lengths"])
            flat = data["flat"].tolist()
            lists = [flat[end - n : end] for n, end in zip(data["lengths"], ends, strict=True)]
            position = 0
            for count in data["layers"].tolist():
                index.links.append(lists[position : position + count])
                position += count
        return index


def exact_search(vectors: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Brute-force top k by inner product, best first."""
    similarity = queries @ vectors.T
    part = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(similarity, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)
