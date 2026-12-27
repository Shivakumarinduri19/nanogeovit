"""Generate the final 3-class LULC classification map on the EuroSAT test split.

Usage:
    python map.py
    python map.py --ckpt checkpoints/nanogeovit_best.pt --out outputs/final_lulc_map.png
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from dataset import EuroSATLULC, LULC_CLASSES
from model import NanoGeoViT
from train import make_transforms

# RGB colors for [Water, Vegetation, Built-up]
CLASS_COLORS = [
    (31, 119, 180),   # Water (blue)
    (44, 160, 44),    # Vegetation (green)
    (214, 39, 40),    # Built-up (red)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--data-root", default="D:/nanogeovit/EuroSAT")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="outputs/final_lulc_map.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    classes = ckpt.get("classes", LULC_CLASSES)

    model = NanoGeoViT(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = EuroSATLULC(args.data_root, args.split, transform=make_transforms(False))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(1).cpu().tolist()
            y_true.extend(y.tolist())
            y_pred.extend(preds)

    n = len(y_true)
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(n, 1)

    cols = 50
    rows = (n + cols - 1) // cols
    tile = 12
    panel_w, panel_h = cols * tile, rows * tile
    pad = 24
    header_h = 64
    footer_h = 44

    rgb_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))
    gt_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))
    pred_panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))

    for idx, (img_path, _) in enumerate(ds.samples):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * tile

        thumb = Image.open(img_path).convert("RGB").resize((tile, tile), Image.BILINEAR)
        rgb_panel.paste(thumb, (x0, y0))

        gt_color = Image.new("RGB", (tile, tile), CLASS_COLORS[y_true[idx]])
        gt_panel.paste(gt_color, (x0, y0))

        pred_color = Image.new("RGB", (tile, tile), CLASS_COLORS[y_pred[idx]])
        pred_panel.paste(pred_color, (x0, y0))

    total_w = pad * 4 + panel_w * 3
    total_h = header_h + panel_h + footer_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    titles = [
        f"Satellite RGB ({args.split}, {n} patches)",
        "Ground Truth LULC",
        f"Predicted LULC (Acc: {acc:.2%})",
    ]
    panels = [rgb_panel, gt_panel, pred_panel]

    draw.text((pad, 14), "NanoGeoViT - Test-Patch Classification Comparison (Montage)", fill=(20, 20, 20))
    for i, (title, panel) in enumerate(zip(titles, panels)):
        px = pad + i * (panel_w + pad)
        draw.text((px, 40), title, fill=(40, 40, 40))
        canvas.paste(panel, (px, header_h))

    # Legend in footer
    lx = pad
    ly = header_h + panel_h + 14
    for cls_name, color in zip(classes, CLASS_COLORS):
        draw.rectangle([lx, ly, lx + 16, ly + 16], fill=color, outline=(60, 60, 60))
        draw.text((lx + 22, ly + 2), cls_name, fill=(20, 20, 20))
        lx += 130

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved final LULC map -> {out_path} ({total_w}x{total_h}, acc={acc:.4f})")


if __name__ == "__main__":
    main()
