"""Validate NanoGeoViT on the EuroSAT validation split.

Usage:
    python validate.py
    python validate.py --ckpt checkpoints/nanogeovit_best.pt --data-root D:/nanogeovit/EuroSAT
"""

import argparse
import torch
from torch.utils.data import DataLoader

from dataset import EuroSATLULC, LULC_CLASSES
from model import NanoGeoViT
from train import make_transforms


def evaluate_split(ckpt_path: str, data_root: str, split: str, batch_size: int = 128):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    classes = ckpt.get("classes", LULC_CLASSES)

    model = NanoGeoViT(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = EuroSATLULC(data_root, split, transform=make_transforms(False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    n_cls = len(classes)
    cm = [[0] * n_cls for _ in range(n_cls)]

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            for t, p in zip(y.tolist(), preds.tolist()):
                cm[t][p] += 1

    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(n_cls))
    acc = correct / max(total, 1)

    print(f"Device: {device}")
    print(f"Split: {split} ({total} samples)")
    print(f"Overall accuracy: {correct}/{total} ({acc:.4f})")
    print(f"\n{'Class':<14} {'Support':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    for i, name in enumerate(classes):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(n_cls)) - tp
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"{name:<14} {support:>8} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f}")

    print("\nConfusion Matrix (rows=true, cols=pred):")
    print("              " + " ".join(f"{c:>10}" for c in classes))
    for i, name in enumerate(classes):
        row_str = " ".join(f"{cm[i][j]:>10}" for j in range(n_cls))
        print(f"{name:<14}{row_str}")

    return acc, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--data-root", default="D:/nanogeovit/EuroSAT")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    evaluate_split(args.ckpt, args.data_root, "validation", args.batch)


if __name__ == "__main__":
    main()
