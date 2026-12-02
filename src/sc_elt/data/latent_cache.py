"""Encode an image dataset with a trained VAE encoder into ``chunk_*.pt`` latent files.

Every image is encoded exactly once, in a fixed shuffled order (seeded), so the cache is
reproducible and an interrupted run can resume where it stopped.
"""

import glob
import os

import torch
from torch.utils.data import DataLoader, Subset

from .datasets import build_image_dataset
from .loaders import extract_images, extract_labels


def encoding_order(dataset, seed: int) -> list[int]:
    """A fixed shuffled order; shard-aware when the dataset provides a ``train_sampler``."""
    if hasattr(dataset, "train_sampler"):
        return list(dataset.train_sampler(seed=seed))
    return torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()


def _existing_chunks(cache_dir: str):
    files = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
    cached = sum(torch.load(f, map_location="cpu", weights_only=True)["latents"].shape[0] for f in files)
    return len(files), cached


def _save_chunk(cache_dir: str, chunk_id: int, latents: list, labels: list) -> int:
    chunk = {"latents": torch.cat(latents)}
    if labels:
        chunk["labels"] = torch.cat(labels)
    torch.save(chunk, os.path.join(cache_dir, f"chunk_{chunk_id:05d}.pt"))
    print(f"chunk {chunk_id}: " + ", ".join(f"{k}={tuple(v.shape)}" for k, v in chunk.items()), flush=True)
    return chunk["latents"].shape[0]


@torch.no_grad()
def build_latent_cache(encoder, cfg, split: str = "train", device=None, chunk_size: int = 9984, seed: int = 0):
    """Encode ``split`` of the dataset described by the ``data`` config block ``cfg``."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = cfg[f"latent_cache_path_{split}"]
    os.makedirs(cache_dir, exist_ok=True)

    dataset = build_image_dataset(cfg, split)
    order = encoding_order(dataset, seed)
    chunk_id, cached = _existing_chunks(cache_dir)
    print(f"{len(order)} images, {cached} already cached, starting at chunk {chunk_id}", flush=True)

    loader = DataLoader(Subset(dataset, order[cached:]), batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    encoder.eval().to(device)
    latents, labels, pending, total = [], [], 0, cached
    for batch in loader:
        mu, _ = encoder(extract_images(batch).to(device, non_blocking=True))
        latents.append(mu.cpu())
        y = extract_labels(batch)
        if y is not None:
            labels.append(torch.as_tensor(y).long())
        pending += mu.shape[0]
        if pending >= chunk_size:
            total += _save_chunk(cache_dir, chunk_id, latents, labels)
            chunk_id, latents, labels, pending = chunk_id + 1, [], [], 0
    if latents:
        total += _save_chunk(cache_dir, chunk_id, latents, labels)
        chunk_id += 1
    print(f"Done: {total} images in {chunk_id} chunks", flush=True)
