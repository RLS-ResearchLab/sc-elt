"""Build a class-balanced ImageNet subset index (N images per class) for ``data.subset_indices``.

Example
-------
python scripts/create_imagenet_subset.py --root ./data/imagenet/data --per-class 200 \
    --output ./data/imagenet_200k_indices.pt
"""

import argparse
import glob
import random

import pyarrow.parquet as pq
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", default="./data/imagenet/data", help="Directory with train-*.parquet shards")
    p.add_argument("--output", default="./data/imagenet_200k_indices.pt")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    files = sorted(glob.glob(f"{args.root}/train-*.parquet"))
    if not files:
        raise SystemExit(f"No train-*.parquet files in {args.root}")

    by_class: dict[int, list[int]] = {}
    index = 0
    for file in files:
        for label in pq.read_table(file, columns=["label"])["label"].to_pylist():
            by_class.setdefault(label, []).append(index)
            index += 1

    rng = random.Random(args.seed)
    selected = []
    for label in sorted(by_class):
        if len(by_class[label]) < args.per_class:
            raise SystemExit(f"Class {label} has only {len(by_class[label])} images")
        selected.extend(rng.sample(by_class[label], args.per_class))
    rng.shuffle(selected)

    torch.save(torch.tensor(selected, dtype=torch.long), args.output)
    print(f"{index} images, {len(by_class)} classes, {len(selected)} selected -> {args.output}")


if __name__ == "__main__":
    main()
