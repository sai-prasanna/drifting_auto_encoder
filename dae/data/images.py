"""Image dataset samplers (MNIST, CIFAR-10, dSprites) via torchvision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, TensorDataset

_DSPRITES_URL = "https://github.com/deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"


def _load_dsprites(data_root: str, img_size: int) -> tuple[TensorDataset, torch.Tensor]:
    """Load dSprites dataset, downloading if needed.

    Returns (TensorDataset of images, factor_values tensor).
    Factor columns: [shape(3), scale(6), rotation(40), x(32), y(32)].
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    npz_path = root / "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"

    if not npz_path.exists():
        print(f"Downloading dSprites to {npz_path} ...")
        import ssl
        import urllib.request

        # Some cluster nodes have broken SSL certs; fall back to unverified
        try:
            urllib.request.urlretrieve(_DSPRITES_URL, npz_path)
        except urllib.error.URLError:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=ctx)
            )
            with opener.open(_DSPRITES_URL) as resp, open(npz_path, "wb") as f:
                f.write(resp.read())
        print("Done.")

    data = np.load(npz_path, allow_pickle=True)
    images = data["imgs"]  # (737280, 64, 64) uint8 binary {0, 1}
    factor_values = data["latents_values"][:, 1:]  # drop color (always white)

    # Keep in [0, 1] (binary: background=0, sprite=1).
    # Do NOT remap to [-1, 1]: dSprites is 93% background; [-1,1] collapses all
    # L2-normed features to one direction (dot≈0.96 with mean, std=0.003) leaving
    # almost no discriminative signal. With [0,1] background=0 contributes nothing
    # to the L2 norm, so features encode only sprite position/shape (std≈0.054).
    imgs_t = torch.from_numpy(images).float()  # (N, 64, 64) in [0, 1]
    imgs_t = imgs_t.unsqueeze(1)  # (N, 1, 64, 64)

    # Resize if needed
    if img_size != 64:
        imgs_t = F.interpolate(
            imgs_t, size=img_size, mode="bilinear", align_corners=False
        )

    factors_t = torch.from_numpy(factor_values.astype(np.float32))  # (N, 5)

    ds = TensorDataset(imgs_t, torch.zeros(len(imgs_t), dtype=torch.long))
    return ds, factors_t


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
        self._factors: torch.Tensor | None = None  # ground-truth factors (dSprites)
        self._factor_buffer: torch.Tensor | None = None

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
        elif dataset == "dsprites":
            ds, self._factors = _load_dsprites(data_root, img_size)
            self.in_channels = 1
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

    def sample_with_factors(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample n images with ground-truth factor values (dSprites only).

        Returns (images [n, C, H, W], factors [n, 5]).
        Factors: shape, scale, rotation, x_pos, y_pos.
        """
        if self._factors is None:
            raise RuntimeError("sample_with_factors() only available for dSprites")

        # Random indices into the full dataset
        indices = torch.randint(0, len(self._factors), (n,))
        factors = self._factors[indices]

        # Get images from dataset via loader's dataset
        ds = self.loader.dataset
        images = ds.tensors[0][indices]  # TensorDataset direct access

        return images.to(self.device), factors.to(self.device)
