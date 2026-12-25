"""Train NanoGeoViT: 3-class LULC classifier on EuroSAT (Water/Vegetation/Built-up).

Usage:
    pip install torch torchvision pillow pandas
    python train.py --data-root D:/nanogeovit/EuroSAT --epochs 20 --batch 64

Output: best checkpoint -> checkpoints/nanogeovit_best.pt
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import EuroSATLULC, LULC_CLASSES

IMG_SIZE = 64
PATCH = 8
NUM_CLASSES = 3


# ---------------------- tiny ViT ----------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch=8, in_ch=3, dim=128):
        super().__init__()
        self.n = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)            # (B, dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, dim)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim=128, heads=4, mlp_ratio=4, drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class NanoGeoViT(nn.Module):
    def __init__(self, img_size=64, patch=8, dim=128, depth=6, heads=4, num_classes=3, drop=0.1):
        super().__init__()
        self.patch = PatchEmbed(img_size, patch, 3, dim)
        n_patches = (img_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, 4, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch(x)
        B = x.size(0)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x[:, 0])
        return self.head(x)


# ---------------------- training ----------------------
def make_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="D:/nanogeovit/EuroSAT")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_ds = EuroSATLULC(args.data_root, "train", transform=make_transforms(True))
    val_ds = EuroSATLULC(args.data_root, "validation", transform=make_transforms(False))
    test_ds = EuroSATLULC(args.data_root, "test", transform=make_transforms(False))
    print("sizes:", len(train_ds), len(val_ds), len(test_ds))
    print("train counts:", dict(train_ds.class_counts()))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = NanoGeoViT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        sched.step()
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:02d}  train_loss={running/len(train_ds):.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "classes": LULC_CLASSES}, out_dir / "nanogeovit_best.pt")
            print("  saved best checkpoint")

    ckpt = torch.load(out_dir / "nanogeovit_best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    test_acc = evaluate(model, test_loader, device)
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
