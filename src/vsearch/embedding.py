"""Image encoder and its contrastive training."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Encoder(nn.Module):
    """28x28 grey image -> unit vector. The projection head is used only in training."""

    def __init__(self, dim: int = 128, projection: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            ResidualBlock(32, 64, 1),
            ResidualBlock(64, dim, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, projection))

    def forward(self, x):
        return F.normalize(self.backbone(x), dim=-1)

    def project(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=-1)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 [n, 28, 28] -> float [n, 1, 28, 28] in [0, 1]."""
    return torch.from_numpy(np.array(images, dtype=np.float32) / 255).unsqueeze(1)


def augment(
    images: torch.Tensor,
    generator: torch.Generator,
    *,
    scale: tuple[float, float] = (0.7, 1.15),
    shift: float = 0.2,
    degrees: float = 12.0,
    flip: bool = True,
    photometric: bool = True,
) -> torch.Tensor:
    """Random zoom, shift, rotation and flip, then brightness, contrast and erasing.

    ``scale`` below 1 zooms in; ``shift`` is a share of half the image width.
    """
    n = len(images)

    def uniform(low, high):
        return low + (high - low) * torch.rand(n, generator=generator)

    angle = uniform(-degrees, degrees) * torch.pi / 180
    zoom = uniform(*scale)
    mirror = torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0) if flip else 1.0
    theta = torch.stack(
        [
            torch.stack([zoom * angle.cos() * mirror, -zoom * angle.sin(), uniform(-shift, shift)]),
            torch.stack([zoom * angle.sin() * mirror, zoom * angle.cos(), uniform(-shift, shift)]),
        ]
    ).permute(2, 0, 1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    out = F.grid_sample(images, grid, align_corners=False)
    if photometric:
        gain, gamma = uniform(0.6, 1.4).view(-1, 1, 1, 1), uniform(0.7, 1.4).view(-1, 1, 1, 1)
        out = (out.clamp(0, 1) ** gamma * gain).clamp(0, 1)
        side = 8
        rows, columns = torch.arange(28), torch.arange(28)
        top = torch.randint(0, 28 - side, (n, 1), generator=generator)
        left = torch.randint(0, 28 - side, (n, 1), generator=generator)
        in_rows = (rows >= top) & (rows < top + side)
        in_columns = (columns >= left) & (columns < left + side)
        out = out.masked_fill((in_rows[:, :, None] & in_columns[:, None, :]).unsqueeze(1), 0.0)
    return out


def contrastive_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    temperature: float,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    """NT-Xent loss on two views of each image (unit vectors).

    With labels it becomes supervised contrastive loss: every image of the same class
    counts as a positive, not only the other view.
    """
    n = len(first)
    vectors = torch.cat([first, second])
    logits = vectors @ vectors.T / temperature
    itself = torch.eye(2 * n, dtype=torch.bool)
    logits = logits.masked_fill(itself, -torch.inf)
    groups = (torch.arange(n) if labels is None else labels).repeat(2)
    positive = (groups[:, None] == groups[None, :]) & ~itself
    log_prob = logits.log_softmax(dim=1).masked_fill(~positive, 0.0)
    return -(log_prob.sum(1) / positive.sum(1)).mean()


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 8
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    temperature: float = 0.2
    supervised: bool = False
    seed: int = 42


def train(images: np.ndarray, labels: np.ndarray, config: TrainConfig, log=print) -> Encoder:
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    data, targets = to_tensor(images), torch.from_numpy(labels.astype(np.int64))
    model = Encoder()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    per_epoch = len(data) // config.batch_size
    if per_epoch == 0:
        raise ValueError("batch_size is larger than the dataset")
    steps = config.epochs * per_epoch
    warmup = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda step: min(1.0, (step + 1) / warmup) * (1 + math.cos(math.pi * step / steps)) / 2,
    )
    started = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        total = 0.0
        order = torch.randperm(len(data), generator=generator)
        for batch in order[: per_epoch * config.batch_size].split(config.batch_size):
            views = [model.project(augment(data[batch], generator)) for _ in range(2)]
            loss = contrastive_loss(
                *views, config.temperature, targets[batch] if config.supervised else None
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        elapsed = time.perf_counter() - started
        log(f"epoch {epoch + 1}/{config.epochs}  loss {total / per_epoch:.3f}  {elapsed:.0f}s")
    return model.eval()


@torch.inference_mode()
def embed(model: Encoder, images: np.ndarray | torch.Tensor, batch_size: int = 1000) -> np.ndarray:
    data = images if isinstance(images, torch.Tensor) else to_tensor(images)
    model.eval()
    return torch.cat([model(batch) for batch in data.split(batch_size)]).numpy()


def save(model: Encoder, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load(path: Path) -> Encoder:
    model = Encoder()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()
