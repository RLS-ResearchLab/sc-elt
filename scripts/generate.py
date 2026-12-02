"""Generate a grid of images from a trained DiT / Looped-DiT / ELT checkpoint.

Examples
--------
python scripts/generate.py --checkpoint checkpoints/<run>/looped_dit_run1_final.pt
python scripts/generate.py --checkpoint <ckpt> --loops 3 --steps 50 --num-images 16 --out samples/loops3.png
"""

import argparse
import os

import torch
import torchvision.utils as vutils

from sc_elt.inference import load_trained_model, nfe_backbone
from sc_elt.utils import sample_labels


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="samples/generated.png")
    p.add_argument("--num-images", type=int, default=16)
    p.add_argument("--nrow", type=int, default=4)
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=50, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=1.0, help="CFG scale (1.0 = off)")
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument(
        "--loops", type=int, default=None, help="Backbone loops (Looped-DiT only). Default: trained loop_steps"
    )
    p.add_argument("--labels", choices=["random", "cycle", "none"], default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vae-checkpoint", default=None, help="Override the VAE path stored in the checkpoint config")
    p.add_argument("--scaling-factor", type=float, default=None)
    p.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA weights")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    trained = load_trained_model(
        args.checkpoint,
        device,
        use_ema=not args.no_ema,
        vae_checkpoint=args.vae_checkpoint,
        scaling_factor=args.scaling_factor,
    )
    model = trained.model
    loops = args.loops or getattr(model, "loop_steps", 1)
    nfe = nfe_backbone(args.steps, loops, args.guidance)
    print(f"checkpoint step {trained.step} | loops {loops} | nfe_backbone {nfe}")

    torch.manual_seed(args.seed)
    labels = sample_labels(model.effective_num_classes, args.num_images, device, mode=args.labels)
    images = trained.generator(args.sampler, args.eta).generate(
        args.num_images, labels, args.steps, args.guidance, loops=args.loops, device=device
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    vutils.save_image(images.cpu(), args.out, nrow=args.nrow)
    print(f"Saved {args.num_images} images to {args.out}")


if __name__ == "__main__":
    main()
