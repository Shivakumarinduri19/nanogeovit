---
license: mit
tags:
  - vision
  - image-classification
  - vision-transformer
  - remote-sensing
  - eurosat
  - lulc
  - pytorch
datasets:
  - eurosat
metrics:
  - accuracy
---

# NanoGeoViT

A compact Vision Transformer (ViT) for 3-class Land Use / Land Cover (LULC) classification on 64x64 RGB satellite imagery from EuroSAT.

![Final 3-Class LULC Classification Map](outputs/final_lulc_map.png)

## Model Architecture

`NanoGeoViT` (`train.py`) is a 6-layer ViT trained from scratch on 64x64 RGB patches:

- **Input size**: `64x64x3`
- **Patch size**: `8x8` (`64` patches + `1` `[CLS]` token)
- **Embedding dimension**: `128`
- **Transformer depth**: `6` blocks
- **Attention heads**: `4`
- **MLP ratio**: `4` (`GELU`)
- **Dropout**: `0.1`
- **Output classes**: `3` (`Water`, `Vegetation`, `Built-up`)

## Dataset & Class Mapping

EuroSAT's 10 classes are mapped to 3 LULC categories in `dataset.py` (`Highway` is excluded):

| LULC Class | EuroSAT Source Classes | Train | Validation | Test |
|---|---|---:|---:|---:|
| **Water** (`0`) | `River`, `SeaLake` | 3,850 | 1,100 | 550 |
| **Vegetation** (`1`) | `AnnualCrop`, `PermanentCrop`, `Forest`, `HerbaceousVegetation`, `Pasture` | 9,450 | 2,700 | 1,350 |
| **Built-up** (`2`) | `Industrial`, `Residential` | 3,850 | 1,100 | 550 |
| **Total** | | **17,150** | **4,900** | **2,450** |

## Evaluation Results

Evaluated on `checkpoints/nanogeovit_best.pt` on GPU (`cuda`):

### Validation Split (`4,900` samples) — **94.78%** (`4644 / 4900`)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Water | 1,100 | 0.9581 | 0.8527 | 0.9024 |
| Vegetation | 2,700 | 0.9342 | 0.9774 | 0.9553 |
| Built-up | 1,100 | 0.9735 | 0.9700 | 0.9718 |

### Test Split (`2,450` samples) — **95.10%** (`2330 / 2450`)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Water | 550 | 0.9556 | 0.8618 | 0.9063 |
| Vegetation | 1,350 | 0.9396 | 0.9800 | 0.9594 |
| Built-up | 550 | 0.9762 | 0.9691 | 0.9726 |

## Training Details

- **Optimizer**: `AdamW` (`lr=3e-4`, `weight_decay=1e-4`)
- **Scheduler**: `CosineAnnealingLR` (`T_max=20`)
- **Epochs**: `20`, **Batch size**: `64`
- **Train augmentations**: Random horizontal flip, random vertical flip, `ColorJitter(0.1, 0.1, 0.1)`, normalization (`mean=0.5`, `std=0.5`)

## Usage

```bash
pip install torch torchvision pillow numpy
```

```bash
# Train
python train.py --data-root D:/nanogeovit/EuroSAT --epochs 20 --batch 64

# Validate
python validate.py

# Test
python test.py

# Generate final LULC classification map
python map.py
```

## Files

- `dataset.py` — `EuroSATLULC` dataset loader
- `train.py` — `NanoGeoViT` model definition and training loop
- `validate.py` — Validation metrics and confusion matrix
- `test.py` — Test metrics and confusion matrix
- `map.py` — Generates `outputs/final_lulc_map.png`
- `checkpoints/nanogeovit_best.pt` — Trained model weights (`model` state dict + `classes`)
- `outputs/final_lulc_map.png` — 3-panel test-set LULC map
