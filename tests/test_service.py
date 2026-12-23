import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vsearch.embedding import Encoder, embed, save
from vsearch.hnsw import HNSW
from vsearch.service import MAX_BYTES, SearchEngine, create_app


@pytest.fixture(scope="module")
def images():
    coarse = np.random.default_rng(0).integers(0, 256, (40, 4, 4), dtype=np.uint8)
    return coarse.repeat(7, axis=1).repeat(7, axis=2)


@pytest.fixture
def engine(images):
    torch.manual_seed(0)
    encoder = Encoder().eval()
    index = HNSW(128)
    index.add(embed(encoder, images))
    return SearchEngine(encoder, index, images)


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as test_client:
        yield test_client


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def test_an_indexed_image_finds_itself(client, images):
    results = client.post("/search?k=3", content=png(images[7])).json()["results"]
    assert len(results) == 3
    assert results[0]["id"] == 7
    assert results[0]["similarity"] == pytest.approx(1, abs=1e-3)


def test_colour_images_of_any_size_are_accepted(client, images):
    colour = np.repeat(np.kron(images[3], np.ones((4, 4), np.uint8))[..., None], 3, axis=2)
    assert client.post("/search", content=png(colour)).json()["results"][0]["id"] == 3


def test_deleted_images_are_not_returned(client, images):
    assert client.delete("/images/7").status_code == 204
    assert client.delete("/images/7").status_code == 404
    results = client.post("/search?k=40", content=png(images[7])).json()["results"]
    assert 7 not in {r["id"] for r in results}


def test_images_can_be_downloaded(client, images):
    with Image.open(io.BytesIO(client.get("/images/5").content)) as image:
        assert np.array_equal(np.asarray(image), images[5])
    assert client.get("/images/40").status_code == 404
    assert client.get("/images/-1").status_code == 404


def test_bad_uploads_are_rejected(client):
    assert client.post("/search", content=b"not an image").status_code == 415
    assert client.post("/search", content=b"").status_code == 415
    assert client.post("/search", content=b"0" * (MAX_BYTES + 1)).status_code == 413


def test_engine_loads_from_disk(engine, images, tmp_path):
    save(engine.encoder, tmp_path / "encoder.pt")
    engine.index.save(tmp_path / "index.npz")
    np.savez_compressed(tmp_path / "images.npz", images=images)
    loaded = SearchEngine.load(tmp_path)
    assert loaded.search(images[2], 5, 50) == engine.search(images[2], 5, 50)
