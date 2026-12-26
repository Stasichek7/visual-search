# Visual search

[![tests](https://github.com/Stasichek7/visual-search/actions/workflows/tests.yml/badge.svg)](https://github.com/Stasichek7/visual-search/actions/workflows/tests.yml)

Show it a crooked picture of a boot and it looks for boots among 60,000 pictures. The search takes a third of a millisecond, and nobody ever told it what a boot is.

Two pieces make that work, and both are written from scratch here: a small network that learns from unlabelled pictures what "similar" means, and an HNSW index, the data structure behind most vector databases, that finds neighbours without looking at everything.

![Moved query images on the left, search results on the right](docs/neighbours.png)

Queries are on the left: test images that were shifted, rotated and zoomed. The eight best matches from the collection follow. Recreate the picture with `python examples/neighbours.py`.

## When the simple method wins

Does a neural network beat old-fashioned PCA? On clean pictures, it does not.

Precision@10 on Fashion-MNIST: the share of the ten best results that belong to the same class as the query. The collection is the 60,000 training images, and the queries are the 10,000 test images.

| Representation | Uses labels | Clean queries | Moved queries |
|---|---|---|---|
| Raw pixels | no | 81.3% | 49.4% |
| PCA, 128 components | no | **81.9%** | 53.3% |
| Untrained network | no | 69.3% | 40.4% |
| **Contrastive network** | no | 79.3% | **75.4%** |
| Contrastive network with labels | yes | 87.3% | 82.4% |

The reason is the data. Fashion-MNIST items are all centred and the same size, so comparing pixels works. Real photos are not like that: once queries are moved, PCA falls to 53% while the network keeps 75%. With labels the same network leads on both.

The movements come from the same family the network was trained on, so this measures the invariance it was taught, not robustness to anything at all.

## Finding a neighbour without knocking on every door

An HNSW index is a map with several zoom levels. The search starts on the top one with few points and long jumps, gets close, and goes down for detail.

1,000 queries against 60,000 vectors of 128 dimensions. Recall is the share of the true ten nearest neighbours that were found.

| `ef` | Recall@10 | Vectors compared | Time per query |
|---|---|---|---|
| 10 | 95.1% | 175 | 0.21 ms |
| 20 | 99.0% | 241 | 0.29 ms |
| 50 | 99.9% | 402 | 0.58 ms |
| 100 | 100% | 613 | 0.99 ms |
| exact search | 100% | 60,000 | 0.60 ms |

HNSW looks at 0.4% of the collection to reach 99% recall. The time advantage is only twofold, because the index is Python code competing with an optimised matrix product. Exact search grows with the size of the collection and HNSW much more slowly, so the gap widens on larger ones. For production use I would take [hnswlib](https://github.com/nmslib/hnswlib) or FAISS.

## How it works

- **Training** (`embedding.py`): two random views of each image should land close together and away from the other images in the batch (NT-Xent loss). Augmentation is written in plain PyTorch. With labels, all images of a class count as matching.
- **Index** (`hnsw.py`): follows [Malkov and Yashunin](https://arxiv.org/abs/1603.09320), including the neighbour selection heuristic that keeps separate clusters connected. It supports adding, deleting and saving.
- **Service** (`service.py`): FastAPI with upload limits.

## Run it

```bash
pip install -e ".[dev]"
vsearch train                 # about 15 minutes on 3 CPU cores
vsearch train --supervised    # only needed for the comparison
vsearch evaluate
vsearch build                 # embeds the collection and builds the index
vsearch benchmark
uvicorn vsearch.service:app
```

```bash
curl -X POST --data-binary @shoe.png "localhost:8000/search?k=5"
```

`GET /images/{id}` returns an indexed image and `DELETE /images/{id}` hides it from results until the service restarts.

## Limitations

- The network sees 28x28 grey images of a single item on an empty background. Ordinary photos would need a larger pretrained model.
- Class membership is a coarse stand-in for similarity. It gives no credit for finding the same style within a class.
- Deleted vectors stay in memory. After many deletes the index should be rebuilt.

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research, MIT license.
