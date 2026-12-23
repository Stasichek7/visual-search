import gzip
import math

import numpy as np
import pytest
import torch

from vsearch.data import load, parse_idx
from vsearch.embedding import (
    Encoder,
    TrainConfig,
    augment,
    contrastive_loss,
    embed,
    to_tensor,
    train,
)
from vsearch.embedding import load as load_encoder
from vsearch.embedding import save as save_encoder
from vsearch.evaluation import PixelPCA, precision_at_k


def bars(n, seed=0):
    """Horizontal or vertical bars at random positions."""
    rng = np.random.default_rng(seed)
    images, labels = np.zeros((n, 28, 28), np.uint8), rng.integers(0, 2, n)
    for image, label in zip(images, labels, strict=True):
        at = rng.integers(4, 21)
        image[(slice(at, at + 4), slice(4, 24)) if label else (slice(4, 24), slice(at, at + 4))] = (
            220
        )
    return images, labels


def idx(array):
    header = bytes([0, 0, 8, array.ndim]) + np.array(array.shape, ">i4").tobytes()
    return header + array.astype(np.uint8).tobytes()


def test_loss_by_hand():
    # Two images whose views agree perfectly and that are orthogonal to each other.
    views = torch.eye(2)
    expected = -math.log(math.e / (math.e + 2))
    assert contrastive_loss(views, views, 1.0).item() == pytest.approx(expected)


def test_supervised_loss_pulls_a_class_together():
    apart = torch.eye(2)
    together = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    labels = torch.tensor([3, 3])
    assert contrastive_loss(together, together, 0.5, labels) < contrastive_loss(
        apart, apart, 0.5, labels
    )


def test_unique_labels_equal_the_unsupervised_loss():
    views = torch.nn.functional.normalize(torch.randn(2, 6, 8), dim=-1)
    labels = torch.arange(6) + 10
    assert torch.isclose(contrastive_loss(*views, 0.2), contrastive_loss(*views, 0.2, labels))


def test_neutral_augmentation_is_the_identity():
    images = to_tensor(bars(4)[0])
    out = augment(
        images,
        torch.Generator(),
        scale=(1, 1),
        shift=0,
        degrees=0,
        flip=False,
        photometric=False,
    )
    assert torch.allclose(out, images, atol=1e-4)


def test_augmentation_varies_and_stays_in_range():
    images = to_tensor(np.repeat(bars(1)[0], 8, axis=0))
    out = augment(images, torch.Generator().manual_seed(0))
    assert out.shape == images.shape
    assert out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out[0], out[1])


def test_training_improves_retrieval_and_encoder_round_trips(tmp_path):
    images, labels = bars(600)
    queries, query_labels = bars(100, seed=1)
    config = TrainConfig(epochs=3, batch_size=100, supervised=True)
    model = train(images, labels, config, log=lambda _: None)
    vectors = embed(model, queries)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert precision_at_k(embed(model, images), labels, vectors, query_labels) > 0.95
    save_encoder(model, tmp_path / "encoder.pt")
    assert np.allclose(embed(load_encoder(tmp_path / "encoder.pt"), queries), vectors, atol=1e-6)


def test_embedding_does_not_depend_on_the_batch():
    images, _ = bars(10)
    model = Encoder().eval()
    assert np.allclose(embed(model, images, 3), embed(model, images), atol=1e-5)


def test_pca_keeps_neighbours():
    images, labels = bars(300)
    pca = PixelPCA(images.astype(np.float32), 20)
    vectors = pca(images.astype(np.float32))
    assert vectors.shape == (300, 20)
    assert precision_at_k(vectors, labels, vectors[:50], labels[:50]) > 0.8


def test_idx_parsing_and_loading(tmp_path):
    images = np.arange(2 * 28 * 28).reshape(2, 28, 28) % 256
    assert np.array_equal(parse_idx(idx(images)), images)
    with pytest.raises(ValueError, match="IDX"):
        parse_idx(b"nonsense")
    (tmp_path / "t10k-images-idx3-ubyte.gz").write_bytes(gzip.compress(idx(images)))
    (tmp_path / "t10k-labels-idx1-ubyte.gz").write_bytes(gzip.compress(idx(np.array([3, 9]))))
    assert load(tmp_path, "t10k")[1].tolist() == [3, 9]
