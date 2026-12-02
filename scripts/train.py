"""Train a stage of the pipeline (ViT-VAE, DiT, Looped-DiT or ELT).

The base config (``--config``) is deep-merged with a stage config (``--model-config``).

Examples
--------
python scripts/train.py --config configs/flowers102.yaml --model-config configs/vae.yaml
python scripts/train.py --config configs/flowers102.yaml --model-config configs/elt.yaml
"""

import argparse

from sc_elt.config import load_config
from sc_elt.trainer import build_trainer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml", help="Base training configuration")
    parser.add_argument("--model-config", required=True, help="Stage / model configuration file")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override optimizer.lr")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.total_steps")
    parser.add_argument("--resume", default=None, help="Checkpoint path (or 'latest') to resume from")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.model_config)

    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["optimizer"]["lr"] = args.lr
    if args.max_steps is not None:
        cfg["train"]["total_steps"] = args.max_steps
    if args.resume is not None:
        cfg["train"]["resume"] = args.resume

    build_trainer(cfg).train()


if __name__ == "__main__":
    main()
