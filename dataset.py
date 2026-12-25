"""EuroSAT -> 3-class LULC dataset loader.

Maps EuroSAT's 10 classes to:
    Water      : River, SeaLake
    Vegetation : AnnualCrop, PermanentCrop, Forest, HerbaceousVegetation, Pasture
    Built-up   : Industrial, Residential
Highway is excluded.
"""

import csv
from pathlib import Path
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    _TORCH = True
except Exception:  # torch not installed; dataset still usable for inspection
    _TORCH = False
    Dataset = object

LULC_CLASSES = ["Water", "Vegetation", "Built-up"]
CLASS_TO_IDX = {c: i for i, c in enumerate(LULC_CLASSES)}

EUROSAT_TO_LULC = {
    "AnnualCrop": "Vegetation",
    "PermanentCrop": "Vegetation",
    "Forest": "Vegetation",
    "HerbaceousVegetation": "Vegetation",
    "Pasture": "Vegetation",
    "Industrial": "Built-up",
    "Residential": "Built-up",
    "River": "Water",
    "SeaLake": "Water",
    # Highway intentionally omitted
}

DEFAULT_TRANSFORM = None


class EuroSATLULC(Dataset):
    def __init__(self, root, split="train", transform=None):
        """
        root  : path to the EuroSAT folder containing train.csv etc.
                (e.g. D:/nanogeovit/EuroSAT)
        split : 'train' | 'validation' | 'test'
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        csv_path = self.root / f"{split}.csv"
        self.samples = []  # (image_path, label_idx)
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cls = row["ClassName"]
                if cls not in EUROSAT_TO_LULC:
                    continue  # skip Highway (and anything unexpected)
                label = CLASS_TO_IDX[EUROSAT_TO_LULC[cls]]
                img_path = self.root / row["Filename"]
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def class_counts(self):
        from collections import Counter
        return Counter(lbl for _, lbl in self.samples)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/nanogeovit/EuroSAT")
    args = ap.parse_args()
    for s in ("train", "validation", "test"):
        d = EuroSATLULC(args.root, s)
        print(s, len(d), dict(d.class_counts()))