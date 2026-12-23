"""Fashion-MNIST loading without extra dependencies."""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASSES = (
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)  # fmt: skip


def load(directory: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Images as uint8 [n, 28, 28] and labels; ``split`` is "train" or "t10k"."""
    images = parse_idx(_fetch(directory, f"{split}-images-idx3-ubyte.gz"))
    labels = parse_idx(_fetch(directory, f"{split}-labels-idx1-ubyte.gz"))
    if len(images) != len(labels):
        raise ValueError("images and labels differ in length")
    return images, labels


def _fetch(directory: Path, name: str) -> bytes:
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE_URL + name, timeout=120) as response:
            path.write_bytes(response.read())
    return gzip.decompress(path.read_bytes())


def parse_idx(raw: bytes) -> np.ndarray:
    """IDX format: two zero bytes, type code, rank, big-endian sizes, then the data."""
    if raw[:3] != b"\x00\x00\x08":
        raise ValueError("not an unsigned-byte IDX file")
    rank = raw[3]
    shape = np.frombuffer(raw, dtype=">i4", count=rank, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * rank).reshape(shape)
