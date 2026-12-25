"""Test NanoGeoViT on the EuroSAT test split.

Usage:
    python test.py
    python test.py --ckpt checkpoints/nanogeovit_best.pt --data-root D:/nanogeovit/EuroSAT
"""

import argparse
from validate import evaluate_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--data-root", default="D:/nanogeovit/EuroSAT")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    evaluate_split(args.ckpt, args.data_root, "test", args.batch)


if __name__ == "__main__":
    main()
