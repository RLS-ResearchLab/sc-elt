"""Datasets and shard-aware samplers.

Image datasets return ``(image, label)`` (or the image alone when unlabelled), in [-1, 1]. Datasets in shards
(Parquet files, latent chunks) provide ``train_sampler()``: a sampler that shuffles shards and
rows within a shard, so that only one shard needs to be in memory at a time.
"""

import glob
import io
import os
import random

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import datasets, transforms

from ..registry import Registry
from ..utils import normalize

# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


class GroupShuffleSampler(Sampler):
    """Shuffle the order of groups, and the order of indices inside each group.

    ``seed=None`` uses the global ``random`` state (seeded by ``set_seed``).
    """

    def __init__(self, groups: list[list[int]], seed: int | None = None):
        self.groups = groups
        self.rng = random.Random(seed) if seed is not None else random

    def __iter__(self):
        order = list(range(len(self.groups)))
        self.rng.shuffle(order)
        for g in order:
            indices = self.groups[g][:]
            self.rng.shuffle(indices)
            yield from indices

    def __len__(self):
        return sum(len(g) for g in self.groups)


# ---------------------------------------------------------------------------
# Parquet image datasets
# ---------------------------------------------------------------------------


class ParquetImageDataset(Dataset):
    """Images stored as encoded bytes in Parquet shards. Keeps the last-read shard in memory.

    Subclasses define which files and rows form a split, and which columns to read.
    """

    columns = ("image", "label")

    def __init__(self, root: str, split: str, transform=None):
        self.transform = transform
        self.files = sorted(glob.glob(self.file_pattern(root, split)))
        if not self.files:
            raise FileNotFoundError(f"No parquet files found: {self.file_pattern(root, split)}")
        rows = [(f, i) for f in self.files for i in range(pq.ParquetFile(f).metadata.num_rows)]
        self.samples = self.select(rows, split)
        self._table, self._table_file = None, None

    def file_pattern(self, root: str, split: str) -> str:
        return f"{root}/{split}-*.parquet"

    def select(self, rows: list, split: str) -> list:
        return rows

    def __len__(self):
        return len(self.samples)

    def _row(self, idx: int) -> dict:
        file, row = self.samples[idx]
        if self._table_file != file:
            self._table, self._table_file = pq.read_table(file, columns=list(self.columns)), file
        return {c: self._table[c][row].as_py() for c in self.columns}

    def __getitem__(self, idx):
        row = self._row(idx)
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return (image, row["label"]) if "label" in row else image

    def train_sampler(self, seed: int | None = None) -> Sampler:
        groups: dict[str, list[int]] = {}
        for i, (file, _) in enumerate(self.samples):
            groups.setdefault(file, []).append(i)
        return GroupShuffleSampler(list(groups.values()), seed)


class ImageNetParquetDataset(ParquetImageDataset):
    """ImageNet in Parquet shards. ``indices_path`` optionally restricts the split to a subset."""

    def __init__(self, root: str, split: str, transform=None, indices_path: str | None = None):
        self.indices_path = indices_path
        super().__init__(root, split, transform)

    def select(self, rows, split):
        if self.indices_path is None:
            return rows
        indices = torch.load(self.indices_path, map_location="cpu", weights_only=True)
        return [rows[i] for i in indices.tolist()]


class FFHQParquetDataset(ParquetImageDataset):
    """FFHQ has only a train split: the last ``val_size`` images form a virtual test split."""

    columns = ("image",)

    def __init__(self, root: str, split: str, transform=None, val_size: int = 1000):
        if split not in ("train", "test"):
            raise ValueError(f"Unknown FFHQ split '{split}', use 'train' or 'test'")
        self.val_size = val_size
        super().__init__(root, split, transform)

    def file_pattern(self, root, split):
        return f"{root}/train-*.parquet"

    def select(self, rows, split):
        if len(rows) <= self.val_size:
            raise ValueError(f"FFHQ has only {len(rows)} images, fewer than val_size={self.val_size}")
        return rows[: -self.val_size] if split == "train" else rows[-self.val_size :]


# ---------------------------------------------------------------------------
# Cached latents
# ---------------------------------------------------------------------------


class ChunkedLatentDataset(Dataset):
    """Pre-encoded VAE latents stored as ``chunk_*.pt`` files with ``latents`` (and ``labels``)."""

    def __init__(self, cache_dir: str):
        self.files = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
        if not self.files:
            raise FileNotFoundError(f"No latent chunks found in {cache_dir}")
        self.sizes = [torch.load(f, map_location="cpu", weights_only=True)["latents"].shape[0] for f in self.files]
        self.offsets = torch.tensor([0, *self.sizes]).cumsum(0)
        self._chunk, self._chunk_idx = None, None

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, idx):
        chunk_idx = int(torch.searchsorted(self.offsets, idx, right=True)) - 1
        if self._chunk_idx != chunk_idx:
            self._chunk = torch.load(self.files[chunk_idx], map_location="cpu", weights_only=True)
            self._chunk_idx = chunk_idx
        local = idx - int(self.offsets[chunk_idx])
        labels = self._chunk.get("labels")
        latent = self._chunk["latents"][local]
        return latent if labels is None else (latent, labels[local])

    def train_sampler(self, seed: int | None = None) -> Sampler:
        groups = [list(range(int(s), int(e))) for s, e in zip(self.offsets[:-1], self.offsets[1:], strict=True)]
        return GroupShuffleSampler(groups, seed)


# ---------------------------------------------------------------------------
# Registry: data.dataset -> builder(cfg, split, transform)
# ---------------------------------------------------------------------------

DATASETS = Registry("dataset")


@DATASETS.register("cifar10")
def cifar10(cfg, split, transform):
    return datasets.CIFAR10(cfg["root"], train=split == "train", transform=transform, download=cfg.get("download", True))


@DATASETS.register("imagefolder")
def imagefolder(cfg, split, transform):
    """Expects ``<root>/<split>/<class>/*.jpg``."""
    return datasets.ImageFolder(f"{cfg['root']}/{split}", transform=transform)


@DATASETS.register("imagenet_parquet")
def imagenet_parquet(cfg, split, transform):
    indices = cfg.get("subset_indices") if split == "train" else None
    return ImageNetParquetDataset(cfg["root"], split, transform, indices_path=indices)


@DATASETS.register("ffhq_parquet")
def ffhq_parquet(cfg, split, transform):
    return FFHQParquetDataset(cfg["root"], split, transform)


def image_transform(image_size: int):
    return transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize])


def build_image_dataset(cfg, split: str) -> Dataset:
    return DATASETS.build(cfg["dataset"].lower(), cfg, split, image_transform(cfg["image_size"]))
