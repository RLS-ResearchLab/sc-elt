"""Compute-quality sweep: FID of one trained Looped-DiT / ELT checkpoint at several loop counts.

FID is reported against nfe_backbone = DDIM steps x loops x CFG multiplier (1 without guidance,
2 with it), the true number of backbone passes. Every loop count uses the same seed, hence the
same initial noise and labels; real-image statistics are computed once.

Example
-------
python scripts/eval_loop_counts.py --checkpoint checkpoints/<run>/looped_dit_run1_final.pt \
    --loops 1 2 3 4 --num-samples 1000 --steps 50 --output results/loop_sweep_elt.csv
"""

import argparse
import csv
import os

import torch
import torchvision.utils as vutils

from sc_elt.data import build_dataloader, extract_images
from sc_elt.evaluation import build_fid_metric
from sc_elt.inference import load_trained_model, nfe_backbone
from sc_elt.models import LoopedDiT
from sc_elt.utils import denormalize, sample_labels


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--loops", type=int, nargs="+", default=None, help="Loop counts (default: 1 .. trained loop_steps)")
    p.add_argument("--num-samples", type=int, default=1000, help="Generated images per loop count")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=50, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real-split", default="test", choices=["test", "train"])
    p.add_argument("--data-root", default=None, help="Override data.root stored in the checkpoint config")
    p.add_argument("--vae-checkpoint", default=None)
    p.add_argument("--scaling-factor", type=float, default=None)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--output", default="results/loop_sweep.csv")
    p.add_argument("--save-grids", action="store_true", help="Save a 16-image grid per loop count next to the CSV")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def plot(rows, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return
    plt.figure(figsize=(6, 4))
    plt.plot([r["nfe_backbone"] for r in rows], [r["fid"] for r in rows], marker="o")
    for r in rows:
        plt.annotate(
            f"{r['loops']} loops", (r["nfe_backbone"], r["fid"]), textcoords="offset points", xytext=(4, 6), fontsize=8
        )
    plt.xlabel("nfe_backbone (DDIM steps x loops x CFG multiplier)")
    plt.ylabel("FID")
    plt.title("FID vs backbone passes")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)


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
    if not isinstance(model, LoopedDiT):
        raise SystemExit("This sweep needs a looped_dit checkpoint.")
    loops_list = args.loops or list(range(1, model.loop_steps + 1))
    if max(loops_list) > model.loop_steps:
        print(f"WARNING: evaluating more loops than trained ({model.loop_steps}).")

    data_cfg = dict(trained.cfg["data"], **({"root": args.data_root} if args.data_root else {}))
    metric = build_fid_metric(device, reset_real_features=False)
    n_real = 0
    for batch in build_dataloader(data_cfg, split=args.real_split):
        images = extract_images(batch).to(device)
        metric.update(denormalize(images), real=True)
        n_real += images.shape[0]
    print(f"Real images ({args.real_split} split): {n_real}")

    out_dir = os.path.dirname(args.output) or "."
    os.makedirs(out_dir, exist_ok=True)
    generator = trained.generator("ddim", args.eta)
    rows = []
    for loops in loops_list:
        torch.manual_seed(args.seed)  # same noise and labels for every loop count
        metric.reset()
        done = 0
        while done < args.num_samples:
            n = min(args.batch_size, args.num_samples - done)
            labels = sample_labels(model.effective_num_classes, n, device)
            images = generator.generate(n, labels, args.steps, args.guidance, loops=loops, device=device)
            metric.update(images, real=False)
            if args.save_grids and done == 0:
                vutils.save_image(images[:16].cpu(), os.path.join(out_dir, f"grid_loops{loops}.png"), nrow=4)
            done += n
        fid = metric.compute().item()
        nfe = nfe_backbone(args.steps, loops, args.guidance)
        print(f"loops={loops} fid={fid:.4f} nfe_backbone={nfe}")
        rows.append(
            {
                "loops": loops,
                "ddim_steps": args.steps,
                "guidance": args.guidance,
                "nfe_network": nfe_backbone(args.steps, 1, args.guidance),
                "nfe_backbone": nfe,
                "fid": round(fid, 3),
                "num_samples": args.num_samples,
                "seed": args.seed,
                "checkpoint_step": trained.step,
                "ema": not args.no_ema,
            }
        )

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output}")
    plot(rows, os.path.splitext(args.output)[0] + ".png")


if __name__ == "__main__":
    main()
