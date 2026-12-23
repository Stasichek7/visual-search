"""Draw docs/neighbours.png: moved test images and what the index returns for them."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vsearch import data
from vsearch.embedding import augment, embed, to_tensor
from vsearch.service import SearchEngine

QUERIES = (0, 11, 18, 23, 28)  # two boots, two sandals and a bag
SCALE, GAP = 3, 4

engine = SearchEngine.load(Path("artifacts/service"))
images, _ = data.load(Path("data"), "t10k")
moved = augment(
    to_tensor(images[list(QUERIES)]),
    torch.Generator().manual_seed(1),
    flip=False,
    photometric=False,
)
rows = []
for query, vector in zip(moved, embed(engine.encoder, moved), strict=True):
    ids, _ = engine.index.search(vector, 8)
    tiles = [(query[0].numpy() * 255).astype(np.uint8), *engine.images[ids]]
    tiles = [np.pad(255 - tile, GAP, constant_values=255) for tile in tiles]
    divider = np.full((tiles[0].shape[0], 6), 255, np.uint8)
    divider[:, 2:4] = 170
    rows.append(np.hstack([tiles[0], divider, *tiles[1:]]))
sheet = Image.fromarray(np.vstack(rows))
Path("docs").mkdir(exist_ok=True)
sheet.resize((sheet.width * SCALE, sheet.height * SCALE), Image.Resampling.NEAREST).save(
    "docs/neighbours.png", optimize=True
)
