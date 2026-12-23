"""HTTP search over an indexed image collection.

Run with ``uvicorn vsearch.service:app``; VSEARCH_ARTIFACTS selects the directory
written by ``vsearch build``.
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from PIL import Image, UnidentifiedImageError

from vsearch.embedding import Encoder, embed
from vsearch.embedding import load as load_encoder
from vsearch.hnsw import HNSW

MAX_BYTES = 5_000_000
MAX_PIXELS = 20_000_000


class SearchEngine:
    """Encoder, index and the indexed images, kept in step with each other."""

    def __init__(self, encoder: Encoder, index: HNSW, images: np.ndarray):
        if len(index.links) != len(images):
            raise ValueError("index and images differ in length")
        self.encoder = encoder
        self.index = index
        self.images = images
        self.lock = Lock()

    @classmethod
    def load(cls, directory: Path) -> SearchEngine:
        with np.load(directory / "images.npz") as data:
            images = data["images"]
        return cls(
            load_encoder(directory / "encoder.pt"), HNSW.load(directory / "index.npz"), images
        )

    def search(self, image: np.ndarray, k: int, ef: int) -> list[dict]:
        vector = embed(self.encoder, image[None])[0]
        with self.lock:
            ids, similarities = self.index.search(vector, k, ef=ef)
        return [
            {"id": int(i), "similarity": round(float(s), 4)}
            for i, s in zip(ids, similarities, strict=True)
        ]

    def delete(self, image_id: int) -> None:
        with self.lock:
            self.index.delete(image_id)


def read_image(raw: bytes) -> np.ndarray:
    """Decode any common format to the encoder's 28x28 grey input."""
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image has too many pixels")
            return np.asarray(image.convert("L").resize((28, 28), Image.Resampling.LANCZOS))
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(415, "Body is not a readable image") from error


def create_app(engine: SearchEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or SearchEngine.load(
            Path(os.getenv("VSEARCH_ARTIFACTS", "artifacts/service"))
        )
        yield

    app = FastAPI(title="Visual search", version="0.1.0", lifespan=lifespan)

    @app.post("/search")
    async def search(
        request: Request,
        k: int = Query(10, ge=1, le=100),
        ef: int = Query(50, ge=1, le=1000, description="Higher is more accurate and slower"),
    ) -> dict:
        """Send the image file as the request body."""
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_BYTES:
                raise HTTPException(413, "Image file is too large")
        return {"results": app.state.engine.search(read_image(bytes(raw)), k, ef)}

    @app.get("/images/{image_id}")
    def image(image_id: int) -> Response:
        images = app.state.engine.images
        if not 0 <= image_id < len(images):
            raise HTTPException(404, "No such image")
        buffer = io.BytesIO()
        Image.fromarray(images[image_id]).save(buffer, format="PNG")
        return Response(buffer.getvalue(), media_type="image/png")

    @app.delete("/images/{image_id}", status_code=204)
    def delete(image_id: int) -> None:
        """Hide an image from future results."""
        try:
            app.state.engine.delete(image_id)
        except KeyError as error:
            raise HTTPException(404, "No such image") from error

    return app


app = create_app()
