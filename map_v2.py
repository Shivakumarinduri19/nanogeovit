"""Generate a 10-class test-patch classification comparison montage for NanoGeoViT v2 on unseen EuroSAT-Spatial.

Usage:
    python map_v2.py
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import tifffile
import torch
import torch.nn.functional as F

from nanogfm import NanoGFM, S2_13_WAVELENGTHS_UM

EUROSAT_CLASSES = sorted([
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
])
EUROSAT_TO_IDX = {c: i for i, c in enumerate(EUROSAT_CLASSES)}

CLASS_COLORS = [
    (217, 179, 130),  # AnnualCrop (tan)
    (34, 139, 34),    # Forest (forest green)
    (152, 223, 138),  # HerbaceousVegetation (light green)
    (127, 127, 127),  # Highway (gray)
    (148, 103, 189),  # Industrial (purple)
    (188, 189, 34),   # Pasture (olive)
    (255, 127, 14),   # PermanentCrop (orange)
    (214, 39, 40),    # Residential (red)
    (23, 190, 207),   # River (cyan)
    (31, 119, 180),   # SeaLake (blue)
]


def load_test_samples():
    txt_path = Path(r"D:\nanogeovit\geo-eval-harness\data\eurosat\eurosat-spatial-test.txt")
    s2_root = Path(r"D:\nanogeovit\EuroSATallBands")
    names = [l.strip() for l in txt_path.read_text().splitlines() if l.strip()]
    xs = torch.empty((len(names), 13, 64, 64), dtype=torch.float32)
    ys = torch.empty((len(names),), dtype=torch.int64)
    rgbs = []
    for i, name in enumerate(names):
        cls_name = Path(name).stem.rsplit("_", 1)[0]
        arr = tifffile.imread(s2_root / cls_name / f"{Path(name).stem}.tif").astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 13 and arr.shape[2] != 13:
            arr = np.transpose(arr, (1, 2, 0))
        rgb = np.clip(arr[:, :, [3, 2, 1]] / 3558.0, 0.0, 1.0)
        rgbs.append((rgb * 255.0).astype(np.uint8))
        t = torch.from_numpy(arr).permute(2, 0, 1)
        xs[i] = ((t / 3558.0).clamp(0.0, 1.5) - 0.5) / 0.5
        ys[i] = EUROSAT_TO_IDX[cls_name]
    return xs, ys, rgbs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\nanogeovit\checkpoints\nanogeovit_v2.pt")
    ap.add_argument("--out", default=r"D:\nanogeovit\outputs\nanogeovit_v2_map.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = NanoGFM().to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    enc.load_state_dict(ckpt["encoder"])
    enc.eval()
    wl = torch.tensor(S2_13_WAVELENGTHS_UM, device=device, dtype=torch.float32)

    # Fit linear head on cached train+val splits (never touching test)
    tr = torch.load(r"D:\nanogeovit\cache\eurosat_spatial_train_64.pt", map_location="cpu", weights_only=True)
    va = torch.load(r"D:\nanogeovit\cache\eurosat_spatial_val_64.pt", map_location="cpu", weights_only=True)
    x_fit = torch.cat([tr["x"], va["x"]], dim=0)
    y_fit = torch.cat([tr["y"], va["y"]], dim=0)

    def extract(x_tensor):
        feats = []
        with torch.no_grad():
            for i in range(0, len(x_tensor), 256):
                xb = x_tensor[i : i + 256].to(device).float()
                feats.append(enc.forward_features(xb, wavelengths=wl).cpu())
        return torch.cat(feats, dim=0)

    f_fit = extract(x_fit).to(device)
    y_fit_d = y_fit.to(device)
    head = torch.nn.Linear(enc.dim, 10).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        F.cross_entropy(head(f_fit), y_fit_d).backward()
        opt.step()

    x_te, y_te, rgbs = load_test_samples()
    f_te = extract(x_te).to(device)
    with torch.no_grad():
        y_pred = head(f_te).argmax(1).cpu().tolist()
    y_true = y_te.tolist()

    n = len(y_true)
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / n

    cols, rows, tile = 75, 72, 10
    panel_w, panel_h = cols * tile, rows * tile
    pad, header_h, footer_h = 24, 64, 72

    rgb_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))
    gt_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))
    pred_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))

    for idx in range(n):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * tile
        thumb = Image.fromarray(rgbs[idx]).resize((tile, tile), Image.BILINEAR)
        rgb_panel.paste(thumb, (x0, y0))
        gt_panel.paste(Image.new("RGB", (tile, tile), CLASS_COLORS[y_true[idx]]), (x0, y0))
        pred_panel.paste(Image.new("RGB", (tile, tile), CLASS_COLORS[y_pred[idx]]), (x0, y0))

    total_w = pad * 4 + panel_w * 3
    total_h = header_h + panel_h + footer_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "NanoGeoViT v2 (13-Band Sentinel-2) - EuroSAT-Spatial Unseen Test Montage", fill=(20, 20, 20))
    titles = [
        f"Satellite RGB ({n} unseen patches)",
        "Ground Truth (10 Classes)",
        f"NanoGeoViT v2 Predicted (Acc: {acc:.2%})",
    ]
    for i, (title, panel) in enumerate(zip(titles, [rgb_panel, gt_panel, pred_panel])):
        px = pad + i * (panel_w + pad)
        draw.text((px, 40), title, fill=(40, 40, 40))
        canvas.paste(panel, (px, header_h))

    for i, (cname, color) in enumerate(zip(EUROSAT_CLASSES, CLASS_COLORS)):
        row_i, col_i = divmod(i, 5)
        lx = pad + col_i * 260
        ly = header_h + panel_h + 12 + row_i * 26
        draw.rectangle([lx, ly, lx + 16, ly + 16], fill=color, outline=(60, 60, 60))
        draw.text((lx + 22, ly + 2), cname, fill=(20, 20, 20))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved NanoGeoViT v2 montage -> {out_path} ({total_w}x{total_h}, acc={acc:.4f})")


if __name__ == "__main__":
    main()
