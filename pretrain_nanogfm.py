"""Self-supervised multimodal MAE pretraining for NanoGFM across satellite, aerial, and drone datasets.

Uses ONLY training splits so held-out test splits (eurosat-spatial test, ucmerced test, etc.)
remain 100% untouched:
  - EuroSATallBands (13-band Sentinel-2, eurosat-spatial-train.txt)
  - Zindi HOTOSM drone RGB (Train.csv)
  - Remote Sensing Data.v2i.yolov8 aerial RGB (train/images)
  - UCMerced aerial RGB (uc_merced-train.txt)
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from nanogfm import NanoGFM, NanoGFMMAE, RGB_WAVELENGTHS_UM, S2_13_WAVELENGTHS_UM


class MultiRGBDataset(Dataset):
    """Unlabeled RGB training corpus across Zindi drone, RemoteSensingYOLOv8, and UCMerced train."""

    def __init__(self, crop_size: int = 64):
        self.paths: list[Path] = []
        # 1. Zindi drone Train.csv
        zindi_root = Path(r"D:\nanogeovit\zindi")
        if (zindi_root / "Train.csv").exists():
            with open(zindi_root / "Train.csv", newline="") as f:
                for row in csv.DictReader(f):
                    p = zindi_root / "images" / f"{row['ID']}.png"
                    if p.exists():
                        self.paths.append(p)

        # 2. Remote Sensing Data.v2i.yolov8 train/images
        yolo_train = Path(r"D:\nanogeovit\Remote Sensing Data.v2i.yolov8\train\images")
        if yolo_train.exists():
            self.paths.extend(sorted(yolo_train.glob("*")))

        # 3. UCMerced train split only
        uc_txt = Path(r"D:\nanogeovit\geo-eval-harness\data\ucmerced\uc_merced-train.txt")
        uc_dir = Path(r"D:\nanogeovit\geo-eval-harness\data\ucmerced\UCMerced_LandUse\Images")
        if uc_txt.exists() and uc_dir.exists():
            for line in uc_txt.read_text().splitlines():
                name = line.strip()
                if not name:
                    continue
                cls_name = "".join(c for c in Path(name).stem if not c.isdigit())
                p = uc_dir / cls_name / name
                if p.exists():
                    self.paths.append(p)

        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(crop_size, scale=(0.25, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


class EuroSATS2TrainDataset(Dataset):
    """13-band Sentinel-2 EuroSAT-Spatial train split (zero test overlap)."""

    def __init__(self, crop_size: int = 64):
        import tifffile

        self._imread = tifffile.imread
        self.crop_size = crop_size
        self.paths: list[Path] = []
        s2_root = Path(r"D:\nanogeovit\EuroSATallBands")
        sp_train = Path(r"D:\nanogeovit\geo-eval-harness\data\eurosat\eurosat-spatial-train.txt")
        if sp_train.exists() and s2_root.exists():
            for line in sp_train.read_text().splitlines():
                name = line.strip()
                if not name:
                    continue
                cls_name = Path(name).stem.rsplit("_", 1)[0]
                p = s2_root / cls_name / f"{Path(name).stem}.tif"
                if p.exists():
                    self.paths.append(p)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = self._imread(self.paths[idx]).astype(np.float32)  # (H, W, 13)
        if arr.ndim == 3 and arr.shape[0] == 13 and arr.shape[2] != 13:
            arr = np.transpose(arr, (1, 2, 0))
        x = torch.from_numpy(arr).permute(2, 0, 1)  # (13, H, W)
        # Scale S2 DN to display-like range and center around 0
        x = (x / 3558.0).clamp(0.0, 1.5)
        x = (x - 0.5) / 0.5
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
        if random.random() < 0.5:
            x = torch.flip(x, dims=[1])
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--out", default="checkpoints/nanogfm_mae.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    rgb_ds = MultiRGBDataset(crop_size=64)
    s2_ds = EuroSATS2TrainDataset(crop_size=64)
    print(f"Pretrain corpus: RGB={len(rgb_ds)} (Zindi+YOLO+UCMerced_train), S2-13={len(s2_ds)} (EuroSAT-Spatial_train)")

    rgb_loader = DataLoader(rgb_ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    s2_loader = DataLoader(s2_ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)

    enc = NanoGFM()
    mae = NanoGFMMAE(enc).to(device)
    wl_rgb = torch.tensor(RGB_WAVELENGTHS_UM, device=device)
    wl_s2 = torch.tensor(S2_13_WAVELENGTHS_UM, device=device)

    opt = torch.optim.AdamW(mae.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        mae.train()
        total_loss = 0.0
        steps = 0
        s2_iter = iter(s2_loader)
        for x_rgb in rgb_loader:
            opt.zero_grad()
            loss_rgb = mae.forward_loss(x_rgb.to(device), wl_rgb, mask_ratio=args.mask_ratio)
            try:
                x_s2 = next(s2_iter)
            except StopIteration:
                s2_iter = iter(s2_loader)
                x_s2 = next(s2_iter)
            loss_s2 = mae.forward_loss(x_s2.to(device), wl_s2, mask_ratio=args.mask_ratio)
            loss = 0.5 * (loss_rgb + loss_s2)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1

        sched.step()
        avg_loss = total_loss / max(steps, 1)
        print(f"epoch {epoch:02d}  mae_loss={avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({"encoder": enc.state_dict(), "mae_loss": best_loss}, out_path)

    print(f"Saved NanoGFM encoder -> {out_path} (best_loss={best_loss:.4f})")


if __name__ == "__main__":
    main()
