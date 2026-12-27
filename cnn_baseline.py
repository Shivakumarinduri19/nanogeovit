"""Train and evaluate a parameter-matched CNN baseline (NanoGeoCNN) on the same 3-class EuroSAT data.

Usage:
    python cnn_baseline.py --data-root D:/nanogeovit/EuroSAT --epochs 20 --batch 64
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from dataset import EuroSATLULC, LULC_CLASSES
from train import evaluate, make_transforms


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class NanoGeoCNN(nn.Module):
    """Lightweight 4-stage ResNet-style CNN (~1.25M params) for 64x64 RGB LULC classification."""

    def __init__(self, in_ch: int = 3, num_classes: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResBlock(64, 64, stride=1)
        self.stage2 = ResBlock(64, 128, stride=2)
        self.stage3 = ResBlock(128, 256, stride=2)
        self.stage4 = ResBlock(256, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.pool(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def measure_latency(model: nn.Module, device: str, iters: int = 200) -> float:
    m = model.to(device).eval()
    x = torch.randn(1, 3, 64, 64, device=device)
    with torch.no_grad():
        for _ in range(20):
            _ = m(x)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return ((time.perf_counter() - start) / iters) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="D:/nanogeovit/EuroSAT")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NanoGeoCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in model.head.parameters())
    print(f"device: {device}")
    print(f"NanoGeoCNN total_params={total_params:,}, backbone_params={total_params - head_params:,}")

    with FlopCounterMode(display=False) as fc:
        _ = model(torch.randn(1, 3, 64, 64, device=device))
    print(f"GFLOPs (batch=1, 64x64x3): {fc.get_total_flops() / 1e9:.4f}")

    train_ds = EuroSATLULC(args.data_root, "train", transform=make_transforms(True))
    val_ds = EuroSATLULC(args.data_root, "validation", transform=make_transforms(False))
    test_ds = EuroSATLULC(args.data_root, "test", transform=make_transforms(False))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2)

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
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        sched.step()
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:02d}  train_loss={running/len(train_ds):.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "classes": LULC_CLASSES}, out_dir / "nanogeocnn_best.pt")

    ckpt = torch.load(out_dir / "nanogeocnn_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    val_acc = evaluate(model, val_loader, device)
    test_acc = evaluate(model, test_loader, device)
    print(f"best_val_acc={val_acc:.4f}  test_acc={test_acc:.4f}")
    print(f"CPU latency (batch=1): {measure_latency(model, 'cpu'):.2f} ms")
    if torch.cuda.is_available():
        print(f"GPU latency (batch=1): {measure_latency(model, 'cuda'):.2f} ms")


if __name__ == "__main__":
    main()
