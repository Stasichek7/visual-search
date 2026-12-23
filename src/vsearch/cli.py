"""Command line: train encoders, compare them, build the index, benchmark it."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vsearch import data
from vsearch.embedding import Encoder, TrainConfig, augment, embed, load, save, to_tensor, train
from vsearch.evaluation import PixelPCA, normalise, precision_at_k
from vsearch.hnsw import HNSW, exact_search


def encoder_path(args, supervised: bool) -> Path:
    return args.artifacts / ("encoder_supervised.pt" if supervised else "encoder.pt")


def run_train(args) -> None:
    images, labels = data.load(args.data, "train")
    config = TrainConfig(epochs=args.epochs, supervised=args.supervised, seed=args.seed)
    save(train(images, labels, config), encoder_path(args, args.supervised))


def run_evaluate(args) -> None:
    """Precision@10 of each representation on clean and on geometrically changed queries."""
    images, labels = data.load(args.data, "train")
    queries, query_labels = data.load(args.data, "t10k")
    moved = augment(
        to_tensor(queries),
        torch.Generator().manual_seed(args.seed),
        flip=False,
        photometric=False,
    )
    moved_pixels = (moved * 255).squeeze(1).numpy()

    def network(model):
        return lambda x: embed(model, x if isinstance(x, torch.Tensor) else x.astype(np.uint8))

    pixels = images.astype(np.float32)
    torch.manual_seed(args.seed)
    methods = {
        "raw pixels": lambda x: normalise(x.reshape(len(x), -1).astype(np.float32)),
        "PCA (128)": PixelPCA(pixels, 128),
        "untrained network": network(Encoder()),
        "contrastive, no labels": network(load(encoder_path(args, False))),
        "contrastive, with labels": network(load(encoder_path(args, True))),
    }
    results = {}
    for name, encode in methods.items():
        is_network = "pixels" not in name and "PCA" not in name
        gallery = encode(images if is_network else pixels)
        sets = {
            "clean": queries if is_network else queries.astype(np.float32),
            "moved": moved if is_network else moved_pixels,
        }
        results[name] = {
            key: precision_at_k(gallery, labels, encode(value), query_labels)
            for key, value in sets.items()
        }
        print(f"{name:26s}", {k: round(v, 3) for k, v in results[name].items()}, flush=True)
    write_json(args.reports / "retrieval.json", results)


def run_build(args) -> None:
    images, _ = data.load(args.data, "train")
    encoder = load(encoder_path(args, args.supervised))
    vectors = embed(encoder, images)
    index = HNSW(vectors.shape[1], seed=args.seed)
    started = time.perf_counter()
    for start in range(0, len(vectors), 10_000):
        index.add(vectors[start : start + 10_000])
        print(f"{len(index)} vectors, {time.perf_counter() - started:.0f}s", flush=True)
    # The service directory is self-contained: an index only fits the encoder it came from.
    service = args.artifacts / "service"
    save(encoder, service / "encoder.pt")
    index.save(service / "index.npz")
    np.savez_compressed(service / "images.npz", images=images)


def run_benchmark(args) -> None:
    """Recall@10 against exact search, comparisons and time per query for several ef."""
    index = HNSW.load(args.artifacts / "service" / "index.npz")
    queries, _ = data.load(args.data, "t10k")
    vectors = embed(load(args.artifacts / "service" / "encoder.pt"), queries[: args.queries])
    truth = exact_search(index.vectors, vectors, 10)

    started = time.perf_counter()
    for vector in vectors:
        exact_search(index.vectors, vector[None], 10)
    exact_ms = (time.perf_counter() - started) / len(vectors) * 1000
    results = {"n_vectors": len(index), "exact_ms": exact_ms, "hnsw": []}
    print(f"exact: {exact_ms:.2f} ms per query")
    for ef in (10, 20, 50, 100, 200):
        index.n_distances = 0
        started = time.perf_counter()
        found = [index.search(vector, 10, ef=ef)[0] for vector in vectors]
        elapsed = time.perf_counter() - started
        row = {
            "ef": ef,
            "recall@10": float(
                np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)])
            ),
            "comparisons": index.n_distances / len(vectors),
            "ms": elapsed / len(vectors) * 1000,
        }
        results["hnsw"].append(row)
        print({k: round(v, 3) for k, v in row.items()})
    write_json(args.reports / "index.json", results)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vsearch", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("train", help="train the encoder on image pairs")
    command.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    command.add_argument("--supervised", action="store_true", help="use class labels too")
    command.set_defaults(run=run_train)

    commands.add_parser("evaluate", help="compare with baselines").set_defaults(run=run_evaluate)

    command = commands.add_parser("build", help="embed the collection and build the index")
    command.add_argument("--supervised", action="store_true")
    command.set_defaults(run=run_build)

    command = commands.add_parser("benchmark", help="index recall and speed")
    command.add_argument("--queries", type=int, default=1000)
    command.set_defaults(run=run_benchmark)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
