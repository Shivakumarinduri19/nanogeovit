"""Train NanoGeoViT v2 jointly on EuroSAT-Spatial (13-band S2, 10 classes) + BigEarthNet V2 (12 S2 + 2 SAR, 19 classes).

Uses ONLY training/validation splits (zero test-set leakage) and random modality dropout
(RGB-3, S2-12/13, SAR-2, S2+SAR-14) to build a compact multimodal, multitask backbone.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from nanogfm import NanoGFM, S2_13_WAVELENGTHS_UM

BENV2_WAVELENGTHS_UM = (
    0.443, 0.490, 0.560, 0.665, 0.705, 0.740,
    0.783, 0.842, 0.865, 0.945, 1.610, 2.190,
    54050.0, 54050.0,
)

BENV2_VIEWS = [
    [3, 2, 1],        # RGB
    list(range(12)),  # S2-12
    [12, 13],         # SAR-2
    list(range(14)),  # S2+SAR-14
]

EUROSAT_VIEWS = [
    [3, 2, 1],        # RGB (B04, B03, B02)
    list(range(13)),  # S2-13
]

EUROSAT_CLASSES = sorted([
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
])
EUROSAT_TO_IDX = {c: i for i, c in enumerate(EUROSAT_CLASSES)}


def load_or_cache_eurosat_spatial(split: str, cache_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_path.exists():
        print(f"Loading cached EuroSAT-Spatial {split} from {cache_path} ...")
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        return data["x"], data["y"]

    txt_path = Path(rf"D:\nanogeovit\geo-eval-harness\data\eurosat\eurosat-spatial-{split}.txt")
    s2_root = Path(r"D:\nanogeovit\EuroSATallBands")
    names = [l.strip() for l in txt_path.read_text().splitlines() if l.strip()]
    print(f"Caching EuroSAT-Spatial {split} ({len(names)} .tif files) -> {cache_path} ...")

    xs = torch.empty((len(names), 13, 64, 64), dtype=torch.float16)
    ys = torch.empty((len(names),), dtype=torch.int64)
    for i, name in enumerate(names):
        cls_name = Path(name).stem.rsplit("_", 1)[0]
        arr = tifffile.imread(s2_root / cls_name / f"{Path(name).stem}.tif").astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 13 and arr.shape[2] != 13:
            arr = np.transpose(arr, (1, 2, 0))
        t = torch.from_numpy(arr).permute(2, 0, 1)
        t = ((t / 3558.0).clamp(0.0, 1.5) - 0.5) / 0.5
        xs[i] = t.half()
        ys[i] = EUROSAT_TO_IDX[cls_name]
        if (i + 1) % 4000 == 0 or (i + 1) == len(names):
            print(f"  {split}: {i + 1}/{len(names)}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": xs, "y": ys}, cache_path)
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default=r"D:\nanogeovit\checkpoints\nanogeovit_v2.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    cache_dir = Path(r"D:\nanogeovit\cache")
    ben_tr = torch.load(cache_dir / "benv2_train_64.pt", map_location="cpu", weights_only=True)
    ben_va = torch.load(cache_dir / "benv2_val_64.pt", map_location="cpu", weights_only=True)
    es_tr_x, es_tr_y = load_or_cache_eurosat_spatial("train", cache_dir / "eurosat_spatial_train_64.pt")
    es_va_x, es_va_y = load_or_cache_eurosat_spatial("val", cache_dir / "eurosat_spatial_val_64.pt")

    ben_tr_loader = DataLoader(TensorDataset(ben_tr["x"], ben_tr["y"]), batch_size=args.batch, shuffle=True, drop_last=True, pin_memory=True)
    ben_va_loader = DataLoader(TensorDataset(ben_va["x"], ben_va["y"]), batch_size=args.batch, shuffle=False, pin_memory=True)
    es_tr_loader = DataLoader(TensorDataset(es_tr_x, es_tr_y), batch_size=args.batch, shuffle=True, drop_last=True, pin_memory=True)
    es_va_loader = DataLoader(TensorDataset(es_va_x, es_va_y), batch_size=args.batch, shuffle=False, pin_memory=True)

    enc = NanoGFM().to(device)
    head_ben = nn.Linear(enc.dim, 19).to(device)
    head_es = nn.Linear(enc.dim, 10).to(device)

    wl_ben = torch.tensor(BENV2_WAVELENGTHS_UM, device=device, dtype=torch.float32)
    wl_es = torch.tensor(S2_13_WAVELENGTHS_UM, device=device, dtype=torch.float32)

    params = list(enc.parameters()) + list(head_ben.parameters()) + list(head_es.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        enc.train()
        head_ben.train()
        head_es.train()
        es_iter = iter(es_tr_loader)
        tr_loss = 0.0
        steps = 0

        for xb_ben, yb_ben in ben_tr_loader:
            try:
                xb_es, yb_es = next(es_iter)
            except StopIteration:
                es_iter = iter(es_tr_loader)
                xb_es, yb_es = next(es_iter)

            xb_ben = xb_ben.to(device, non_blocking=True).float()
            yb_ben = yb_ben.to(device, non_blocking=True).float()
            xb_es = xb_es.to(device, non_blocking=True).float()
            yb_es = yb_es.to(device, non_blocking=True)

            if random.random() < 0.5:
                xb_ben = torch.flip(xb_ben, dims=[3])
                xb_es = torch.flip(xb_es, dims=[3])
            if random.random() < 0.5:
                xb_ben = torch.flip(xb_ben, dims=[2])
                xb_es = torch.flip(xb_es, dims=[2])

            v_ben = random.choice(BENV2_VIEWS)
            v_es = random.choice(EUROSAT_VIEWS)

            opt.zero_grad()
            f_ben = enc.forward_features(xb_ben[:, v_ben], wavelengths=wl_ben[v_ben])
            f_es = enc.forward_features(xb_es[:, v_es], wavelengths=wl_es[v_es])
            loss_ben = F.binary_cross_entropy_with_logits(head_ben(f_ben), yb_ben)
            loss_es = F.cross_entropy(head_es(f_es), yb_es)
            loss = loss_ben + loss_es
            loss.backward()
            opt.step()
            tr_loss += loss.item()
            steps += 1

        sched.step()
        enc.eval()
        head_ben.eval()
        head_es.eval()

        va_ben_bce = 0.0
        with torch.no_grad():
            for xb, yb in ben_va_loader:
                f = enc.forward_features(xb.to(device).float(), wavelengths=wl_ben)
                va_ben_bce += F.binary_cross_entropy_with_logits(head_ben(f), yb.to(device).float()).item() * xb.size(0)
            va_ben_bce /= len(ben_va["x"])

            correct = 0
            for xb, yb in es_va_loader:
                f = enc.forward_features(xb.to(device).float(), wavelengths=wl_es)
                correct += (head_es(f).argmax(1).cpu() == yb).sum().item()
            va_es_acc = correct / len(es_va_y)

        # Combined selection score: EuroSAT-Spatial val acc - BENV2 val BCE
        score = va_es_acc - va_ben_bce
        print(f"epoch {epoch:02d}  loss={tr_loss/steps:.4f}  benv2_val_bce={va_ben_bce:.4f}  es_val_acc={va_es_acc:.4f}")
        if score > best_score:
            best_score = score
            torch.save({"encoder": enc.state_dict(), "es_val_acc": va_es_acc, "benv2_val_bce": va_ben_bce}, out_path)

    print(f"Saved NanoGeoViT v2 -> {out_path} (best_score={best_score:.4f})")


if __name__ == "__main__":
    main()
