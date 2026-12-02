import torch
from conftest import tiny_vae_cfg
from PIL import Image

from sc_elt.data import ChunkedLatentDataset, build_dataloader, build_latent_cache, build_latent_dataloader
from sc_elt.models import build_model


def make_imagefolder(root, n_per_class=(3, 2)):
    for label, n in enumerate(n_per_class):
        folder = root / "train" / f"{label:03d}"
        folder.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (40, 40), color=(40 * i, 80 * label, 0)).save(folder / f"{i}.jpg")


def data_cfg(tmp_path, batch_size=2):
    return {
        "dataset": "imagefolder",
        "root": str(tmp_path / "images"),
        "image_size": 32,
        "batch_size": batch_size,
        "num_workers": 0,
        "latent_cache_path_train": str(tmp_path / "latents_train"),
    }


def test_imagefolder_loader_normalises_to_minus_one_one(tmp_path):
    make_imagefolder(tmp_path / "images")
    images, labels = next(iter(build_dataloader(data_cfg(tmp_path), "train")))
    assert images.shape == (2, 3, 32, 32) and images.min() >= -1 and images.max() <= 1
    assert labels.dtype == torch.long


def test_latent_cache_keeps_every_image_and_resumes(tmp_path):
    make_imagefolder(tmp_path / "images")  # 5 images: not a multiple of the batch size
    cfg = data_cfg(tmp_path)
    encoder = build_model(tiny_vae_cfg()).encoder

    build_latent_cache(encoder, cfg, "train", device="cpu", chunk_size=4)
    dataset = ChunkedLatentDataset(cfg["latent_cache_path_train"])
    assert len(dataset) == 5 and dataset.sizes == [4, 1]
    latent, label = dataset[4]
    assert latent.shape == (16, 4) and label.dtype == torch.long

    build_latent_cache(encoder, cfg, "train", device="cpu", chunk_size=4)  # nothing left to encode
    assert len(ChunkedLatentDataset(cfg["latent_cache_path_train"])) == 5

    batches = list(build_latent_dataloader(cfg, "train"))
    assert len(batches) == 2 and all(b[0].shape == (2, 16, 4) for b in batches)  # drop_last when training
