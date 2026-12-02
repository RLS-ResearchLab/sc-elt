"""Encode a dataset split with a trained VAE into a latent cache (needed by the diffusion stages).

The ``data`` block of ``--config`` selects the dataset and the cache directories
(``latent_cache_path_train`` / ``latent_cache_path_test``). Re-running resumes an interrupted cache.

Example
-------
python scripts/build_latent_cache.py --config configs/flowers102.yaml \
    --vae-checkpoint checkpoints/<vae_run>/vae_run1_final.pt --split train
"""

import argparse

import torch

from sc_elt.config import load_yaml
from sc_elt.data import build_latent_cache
from sc_elt.inference import build_vae_from_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="Config file with a data block")
    p.add_argument("--vae-checkpoint", required=True)
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--chunk-size", type=int, default=9984)
    p.add_argument("--seed", type=int, default=0, help="Seed of the (fixed) encoding order")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | VAE: {args.vae_checkpoint}")
    vae = build_vae_from_checkpoint(args.vae_checkpoint, device=device)
    build_latent_cache(vae.encoder, load_yaml(args.config)["data"], args.split, device, args.chunk_size, args.seed)


if __name__ == "__main__":
    main()
