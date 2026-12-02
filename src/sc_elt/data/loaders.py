"""DataLoader construction and batch unpacking."""

import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import ChunkedLatentDataset, build_image_dataset


def make_loader(dataset: Dataset, cfg, shuffle: bool) -> DataLoader:
    """Standard loader. When shuffling, a dataset's own ``train_sampler`` is preferred."""
    sampler = dataset.train_sampler() if shuffle and hasattr(dataset, "train_sampler") else None
    workers = cfg["num_workers"]
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        sampler=sampler,
        shuffle=shuffle and sampler is None,
        drop_last=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def build_dataloader(cfg, split: str = "train") -> DataLoader:
    """Image loader; the train split is shuffled, other splits are read in order."""
    return make_loader(build_image_dataset(cfg, split), cfg, shuffle=split == "train")


def build_latent_dataloader(cfg, split: str = "train") -> DataLoader:
    return make_loader(ChunkedLatentDataset(cfg[f"latent_cache_path_{split}"]), cfg, shuffle=split == "train")


def extract_images(batch) -> torch.Tensor:
    if torch.is_tensor(batch):
        return batch
    if isinstance(batch, (tuple, list)):
        return batch[0]
    if isinstance(batch, dict):
        return batch["image"] if "image" in batch else batch["images"]
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def extract_labels(batch) -> torch.Tensor | None:
    if isinstance(batch, (tuple, list)) and len(batch) > 1:
        return batch[1]
    if isinstance(batch, dict):
        return batch.get("label", batch.get("labels"))
    return None
