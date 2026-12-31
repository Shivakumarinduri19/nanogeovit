"""Binary image classification (Road vs. No-Road) on D:/nanogeovit/zindi drone images.

1. Frozen EuroSAT-trained NanoGeoViT features + logistic regression probe
2. End-to-end NanoGeoViT trained from scratch on Zindi drone images

Usage:
    python zindi_classify.py --epochs 10
"""

import argparse
import csv
import random
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import NanoGeoViT
from validate import load_model


class ZindiRoadDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def load_stratified_splits(root: str, seed: int = 0):
    root_path = Path(root)
    pos, neg = [], []
    with open(root_path / "Train.csv", newline="") as f:
        for row in csv.DictReader(f):
            p = root_path / "images" / f"{row['ID']}.png"
            label = 0 if "EMPTY" in row["geometry"] else 1
            (neg if label == 0 else pos).append((p, label))

    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)

    def split_list(items):
        n = len(items)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        return items[:n_tr], items[n_tr : n_tr + n_va], items[n_tr + n_va :]

    p_tr, p_va, p_te = split_list(pos)
    n_tr, n_va, n_te = split_list(neg)
    train_s = p_tr + n_tr
    val_s = p_va + n_va
    test_s = p_te + n_te
    rng.shuffle(train_s)
    rng.shuffle(val_s)
    rng.shuffle(test_s)
    return train_s, val_s, test_s


def compute_metrics(y_true: list[int], y_pred: list[int]):
    cm = [[0, 0], [0, 0]]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    total = len(y_true)
    acc = (cm[0][0] + cm[1][1]) / max(total, 1)
    rec0 = cm[0][0] / max(cm[0][0] + cm[0][1], 1)
    rec1 = cm[1][1] / max(cm[1][0] + cm[1][1], 1)
    bal_acc = 0.5 * (rec0 + rec1)
    f1s = []
    for c in (0, 1):
        tp = cm[c][c]
        fp = cm[1 - c][c]
        fn = cm[c][1 - c]
        f1s.append((2 * tp) / max(2 * tp + fp + fn, 1))
    return acc, bal_acc, 0.5 * (f1s[0] + f1s[1]), cm


def extract_features(model: NanoGeoViT, loader: DataLoader, device: str):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            feats.append(model.forward_features(x.to(device)).cpu())
            labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zindi-root", default=r"D:\nanogeovit\zindi")
    ap.add_argument("--eurosat-ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_s, val_s, test_s = load_stratified_splits(args.zindi_root, seed=0)
    print(f"Splits: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    eval_tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    train_tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    tr_eval_loader = DataLoader(ZindiRoadDataset(train_s, eval_tf), batch_size=args.batch, shuffle=False)
    va_loader = DataLoader(ZindiRoadDataset(val_s, eval_tf), batch_size=args.batch, shuffle=False)
    te_loader = DataLoader(ZindiRoadDataset(test_s, eval_tf), batch_size=args.batch, shuffle=False)

    # 1. Frozen EuroSAT NanoGeoViT + linear probe
    frozen_model, _ = load_model(args.eurosat_ckpt, device)
    x_tr, y_tr = extract_features(frozen_model, tr_eval_loader, device)
    x_va, y_va = extract_features(frozen_model, va_loader, device)
    x_te, y_te = extract_features(frozen_model, te_loader, device)

    probe = torch.nn.Linear(128, 2).to(device)
    opt_p = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    x_tr_d, y_tr_d = x_tr.to(device), y_tr.to(device)
    for _ in range(200):
        opt_p.zero_grad()
        F.cross_entropy(probe(x_tr_d), y_tr_d).backward()
        opt_p.step()
    with torch.no_grad():
        preds_p = probe(x_te.to(device)).argmax(1).cpu().tolist()
    acc, bacc, mf1, cm = compute_metrics(y_te.tolist(), preds_p)
    print(f"\n[1] Frozen EuroSAT NanoGeoViT + Linear Probe (Zindi Test):")
    print(f"    acc={acc:.4f}  bal_acc={bacc:.4f}  macro_f1={mf1:.4f}  cm={cm}")

    # 2. Train NanoGeoViT from scratch on Zindi drone images
    tr_loader = DataLoader(ZindiRoadDataset(train_s, train_tf), batch_size=args.batch, shuffle=True)
    model = NanoGeoViT(num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_bacc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for x, y in va_loader:
                vp.extend(model(x.to(device)).argmax(1).cpu().tolist())
                vt.extend(y.tolist())
        vacc, vbacc, vf1, _ = compute_metrics(vt, vp)
        print(f"epoch {epoch:02d}  val_acc={vacc:.4f}  val_bal_acc={vbacc:.4f}  val_macro_f1={vf1:.4f}")
        if vbacc > best_bacc:
            best_bacc = vbacc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    tp, tt = [], []
    with torch.no_grad():
        for x, y in te_loader:
            tp.extend(model(x.to(device)).argmax(1).cpu().tolist())
            tt.extend(y.tolist())
    acc, bacc, mf1, cm = compute_metrics(tt, tp)
    print(f"\n[2] NanoGeoViT Trained on Zindi (Zindi Test):")
    print(f"    acc={acc:.4f}  bal_acc={bacc:.4f}  macro_f1={mf1:.4f}  cm={cm}")


if __name__ == "__main__":
    main()
