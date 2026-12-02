"""Download Oxford Flowers-102 and write it in the ``imagefolder`` layout used by configs/flowers102.yaml:

    <out>/train/<class>/*.jpg
    <out>/test/<class>/*.jpg

Example
-------
python scripts/prepare_flowers102.py --out data/flowers102
"""

import argparse
import os

from torchvision.datasets import Flowers102


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", default="data/flowers102")
    p.add_argument("--download-dir", default="data/raw")
    args = p.parse_args()

    for split in ("train", "test"):
        dataset = Flowers102(args.download_dir, split=split, download=True)
        for i, (image, label) in enumerate(dataset):
            class_dir = os.path.join(args.out, split, f"{label:03d}")
            os.makedirs(class_dir, exist_ok=True)
            image.save(os.path.join(class_dir, f"{i}.jpg"))
        print(f"{split}: {len(dataset)} images")


if __name__ == "__main__":
    main()
