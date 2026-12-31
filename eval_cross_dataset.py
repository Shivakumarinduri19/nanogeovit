"""Zero-shot cross-dataset evaluation: models trained on EuroSAT tested on Remote Sensing Data.v2i.yolov8 crops.

Maps overlapping Remote Sensing Data classes to EuroSAT's 3 LULC classes:
    Water      : Lake, River
    Vegetation : Agriculture, Forest, Grassland
    Built-up   : City, Airport, Parking, Port
Other classes (Beach, Desert, Highway, Mountain, Railway) are excluded.
"""

import argparse
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from dataset import CLASS_TO_IDX, LULC_CLASSES
from train import make_transforms
from validate import load_model
from cnn_baseline import NanoGeoCNN

YOLO_NAMES = [
    "Agriculture", "Airport", "Beach", "City", "Desert",
    "Forest", "Grassland", "Highway", "Lake", "Mountain",
    "Parking", "Port", "Railway", "River",
]

YOLO_TO_LULC = {
    "Lake": "Water",
    "River": "Water",
    "Agriculture": "Vegetation",
    "Forest": "Vegetation",
    "Grassland": "Vegetation",
    "City": "Built-up",
    "Airport": "Built-up",
    "Parking": "Built-up",
    "Port": "Built-up",
}


def parse_yolo_box(parts: list[str], img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Convert YOLOv8 bbox (5 cols) or polygon (>=7 cols) to pixel (x1, y1, x2, y2)."""
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        cx, cy, w, h = vals
        x1 = max(0, int((cx - w / 2) * img_w))
        y1 = max(0, int((cy - h / 2) * img_h))
        x2 = min(img_w, int((cx + w / 2) * img_w))
        y2 = min(img_h, int((cy + h / 2) * img_h))
        return x1, y1, x2, y2
    xs = vals[0::2]
    ys = vals[1::2]
    x1 = max(0, int(min(xs) * img_w))
    y1 = max(0, int(min(ys) * img_h))
    x2 = min(img_w, int(max(xs) * img_w))
    y2 = min(img_h, int(max(ys) * img_h))
    return x1, y1, x2, y2


class YoloCropLULCDataset(Dataset):
    """Crops labeled regions from YOLOv8 splits and maps them to 3-class LULC."""

    def __init__(self, root: str, splits=("train", "valid", "test"), min_size: int = 16, transform=None):
        self.transform = transform
        self.samples: list[tuple[Path, tuple[int, int, int, int], int]] = []
        root_path = Path(root)
        for split in splits:
            img_dir = root_path / split / "images"
            lbl_dir = root_path / split / "labels"
            for img_path in sorted(img_dir.glob("*")):
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    continue
                with Image.open(img_path) as im:
                    w, h = im.size
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cls_name = YOLO_NAMES[cls_id]
                    if cls_name not in YOLO_TO_LULC:
                        continue
                    box = parse_yolo_box(parts, w, h)
                    if (box[2] - box[0]) < min_size or (box[3] - box[1]) < min_size:
                        continue
                    label = CLASS_TO_IDX[YOLO_TO_LULC[cls_name]]
                    self.samples.append((img_path, box, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, box, label = self.samples[idx]
        with Image.open(img_path) as im:
            crop = im.convert("RGB").crop(box).resize((64, 64), Image.BILINEAR)
        if self.transform is not None:
            crop = self.transform(crop)
        return crop, label


def eval_model(name: str, model: torch.nn.Module, loader: DataLoader, device: str):
    model.eval()
    n_cls = len(LULC_CLASSES)
    cm = [[0] * n_cls for _ in range(n_cls)]
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(1).cpu().tolist()
            for t, p in zip(y.tolist(), preds):
                cm[t][p] += 1
    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(n_cls))
    print(f"\n=== {name} on Remote Sensing Data.v2i.yolov8 ({total} crops) ===")
    print(f"Overall accuracy: {correct}/{total} ({correct/total:.4f})")
    print(f"{'Class':<14} {'Support':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    for i, cname in enumerate(LULC_CLASSES):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(n_cls)) - tp
        sup = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"{cname:<14} {sup:>8} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print("              " + " ".join(f"{c:>10}" for c in LULC_CLASSES))
    for i, cname in enumerate(LULC_CLASSES):
        print(f"{cname:<14}" + " ".join(f"{cm[i][j]:>10}" for j in range(n_cls)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-root", default=r"D:\nanogeovit\Remote Sensing Data.v2i.yolov8")
    ap.add_argument("--vit-ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--cnn-ckpt", default="checkpoints/nanogeocnn_best.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = YoloCropLULCDataset(args.yolo_root, transform=make_transforms(False))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"Device: {device}, Total mapped crops: {len(ds)}")

    vit, _ = load_model(args.vit_ckpt, device)
    eval_model("NanoGeoViT (EuroSAT -> RemoteSensingYOLOv8)", vit, loader, device)

    if Path(args.cnn_ckpt).exists():
        cnn = NanoGeoCNN().to(device)
        cnn_ckpt = torch.load(args.cnn_ckpt, map_location=device, weights_only=True)
        cnn.load_state_dict(cnn_ckpt["model"])
        eval_model("NanoGeoCNN (EuroSAT -> RemoteSensingYOLOv8)", cnn, loader, device)


if __name__ == "__main__":
    main()
