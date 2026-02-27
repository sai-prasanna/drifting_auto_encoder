"""Image dataset samplers (MNIST, CIFAR-10) via torchvision."""

from __future__ import annotations

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader


class ImageDataSampler:
    """Wraps a torchvision dataset into the DataSampler protocol (infinite cycling)."""

    def __init__(
        self,
        dataset: str = "mnist",
        img_size: int = 32,
        data_root: str = "./data",
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device

        if dataset == "mnist":
            transform = T.Compose(
                [
                    T.Resize(img_size),
                    T.ToTensor(),
                    T.Normalize([0.5], [0.5]),
                ]
            )
            ds = torchvision.datasets.MNIST(
                data_root, train=True, download=True, transform=transform
            )
            self.in_channels = 1
        elif dataset == "cifar10":
            transform = T.Compose(
                [
                    T.Resize(img_size),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize([0.5] * 3, [0.5] * 3),
                ]
            )
            ds = torchvision.datasets.CIFAR10(
                data_root, train=True, download=True, transform=transform
            )
            self.in_channels = 3
        else:
            raise ValueError(f"Unknown image dataset: {dataset}")

        self.loader = DataLoader(
            ds, batch_size=4096, shuffle=True, num_workers=2, drop_last=True
        )
        self._iter = iter(self.loader)
        self._buffer: torch.Tensor | None = None
        self._label_buffer: torch.Tensor | None = None
        self._buf_idx = 0

    def _refill(self):
        try:
            batch = next(self._iter)
        except StopIteration:
            self._iter = iter(self.loader)
            batch = next(self._iter)
        self._buffer = batch[0]
        self._label_buffer = batch[1]
        self._buf_idx = 0

    def sample(self, n: int) -> torch.Tensor:
        """Sample n images, cycling through the dataset."""
        chunks: list[torch.Tensor] = []
        remaining = n
        while remaining > 0:
            if self._buffer is None or self._buf_idx >= self._buffer.shape[0]:
                self._refill()
            avail = self._buffer.shape[0] - self._buf_idx
            take = min(avail, remaining)
            chunks.append(self._buffer[self._buf_idx : self._buf_idx + take])
            self._buf_idx += take
            remaining -= take
        return torch.cat(chunks, dim=0).to(self.device)

    def sample_with_labels(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample n images with their ground-truth labels."""
        img_chunks: list[torch.Tensor] = []
        lbl_chunks: list[torch.Tensor] = []
        remaining = n
        while remaining > 0:
            if self._buffer is None or self._buf_idx >= self._buffer.shape[0]:
                self._refill()
            avail = self._buffer.shape[0] - self._buf_idx
            take = min(avail, remaining)
            img_chunks.append(self._buffer[self._buf_idx : self._buf_idx + take])
            lbl_chunks.append(self._label_buffer[self._buf_idx : self._buf_idx + take])
            self._buf_idx += take
            remaining -= take
        return (
            torch.cat(img_chunks, dim=0).to(self.device),
            torch.cat(lbl_chunks, dim=0).to(self.device),
        )
