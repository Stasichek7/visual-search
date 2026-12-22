import numpy as np
import pytest

from vsearch.hnsw import HNSW, exact_search


def unit(rng, n, dim=16):
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def recall(index, vectors, queries, k=10, ef=60):
    truth = exact_search(vectors, queries, k)
    found = [index.search(q, k, ef=ef)[0] for q in queries]
    return np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth, strict=True)])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return unit(rng, 1500), unit(rng, 50)


@pytest.fixture(scope="module")
def index(data):
    built = HNSW(16, m=12, ef_construction=80)
    built.add(data[0])
    return built


def test_recall_is_high_with_far_fewer_comparisons(index, data):
    before = index.n_distances
    assert recall(index, *data) > 0.95
    assert (index.n_distances - before) / 50 < 1500 * 0.6


def test_wider_search_does_not_lose_recall(index, data):
    assert recall(index, *data, ef=10) <= recall(index, *data, ef=200)


def test_results_are_sorted_and_similarities_are_correct(index, data):
    ids, similarities = index.search(data[1][0], 10)
    assert (np.diff(similarities) <= 0).all()
    assert np.allclose(similarities, data[0][ids] @ data[1][0], atol=1e-6)


def test_degree_limits_and_layer_membership(index):
    for links in index.links:
        for layer, neighbours in enumerate(links):
            assert len(neighbours) <= (12 if layer else 24)
            assert len(set(neighbours)) == len(neighbours)
            assert all(len(index.links[n]) > layer for n in neighbours)


def test_well_separated_clusters_stay_reachable():
    rng = np.random.default_rng(1)
    centres = unit(rng, 10)
    points = np.repeat(centres, 60, axis=0) + rng.normal(scale=0.02, size=(600, 16))
    points = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    index = HNSW(16, m=8)
    index.add(points)  # one cluster after another, the hardest order
    assert recall(index, points, centres) > 0.9


def test_deleted_nodes_disappear_from_results(data):
    index = HNSW(16)
    index.add(data[0][:300])
    victims = index.search(data[1][0], 5)[0]
    for node in victims:
        index.delete(node)
    ids, _ = index.search(data[1][0], 5)
    assert len(ids) == 5 and not set(ids) & set(victims)
    assert len(index) == 295
    with pytest.raises(KeyError):
        index.delete(victims[0])


def test_incremental_adds_continue_the_ids(data):
    index = HNSW(16)
    assert index.add(data[0][:3]).tolist() == [0, 1, 2]
    assert index.add(data[0][3:5]).tolist() == [3, 4]
    assert index.search(data[0][4], 1)[0].tolist() == [4]


def test_save_and_load(index, data, tmp_path):
    index.save(tmp_path / "index.npz")
    restored = HNSW.load(tmp_path / "index.npz")
    for query in data[1][:10]:
        assert np.array_equal(restored.search(query, 10)[0], index.search(query, 10)[0])
    restored.add(data[1][:1])
    assert restored.search(data[1][0], 1)[0].tolist() == [1500]


def test_edge_cases():
    index = HNSW(4)
    assert len(index.search(np.ones(4), 3)[0]) == 0
    index.add(np.eye(4)[:2])
    assert len(index.search(np.ones(4), 10)[0]) == 2
    with pytest.raises(ValueError, match="expected shape"):
        index.search(np.ones(3), 1)
    with pytest.raises(ValueError, match="expected shape"):
        index.add(np.ones((2, 3)))
