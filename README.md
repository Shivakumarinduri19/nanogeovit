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

![Test-Patch Classification Comparison Montage](outputs/final_lulc_map.png)

*(50×49 montage of the 2,450 EuroSAT RGB test patches: Satellite RGB, Ground Truth LULC, and NanoGeoViT Predicted LULC at 96.20% accuracy — not a geographic map.)*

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

### 1. 3-Class LULC Task (`Water` / `Vegetation` / `Built-up`)

Evaluated on `checkpoints/nanogeovit_best.pt` (and equivalently `model.safetensors`) on GPU (`cuda`):

#### Validation Split (`4,900` samples) — **94.78%** (`4644 / 4900`)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Water | 1,100 | 0.9581 | 0.8527 | 0.9024 |
| Vegetation | 2,700 | 0.9342 | 0.9774 | 0.9553 |
| Built-up | 1,100 | 0.9735 | 0.9700 | 0.9718 |

#### Test Split (`2,450` samples) — **96.20%** (`2357 / 2450`)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Water | 550 | 0.9447 | 0.9000 | 0.9218 |
| Vegetation | 1,350 | 0.9573 | 0.9793 | 0.9681 |
| Built-up | 550 | 0.9908 | 0.9818 | 0.9863 |

### 2. 10-Class `geo-eval-harness` Frozen-Feature Probes (Separate Benchmark)

Evaluated on frozen `128`-d `[CLS]` features (`model_native` display-scale normalization via `to_rgb_display_scale` followed by `(x - 0.5) / 0.5`, `64x64` RGB, `16,200` train / `5,400` val / `5,400` test, `200` bootstrap samples):

| Dataset | `knn5` Accuracy (95% CI) | `linear` Probe Accuracy (95% CI) |
|---|---:|---:|
| `eurosat` | 0.8135 (`[0.8016, 0.8254]`) | 0.8448 (`[0.8340, 0.8546]`) |
| `eurosat-spatial` | 0.7278 (`[0.7124, 0.7383]`) | 0.7730 (`[0.7618, 0.7854]`) |

> **Train–Test Overlap Disclosure:** `NanoGeoViT` was pretrained on the 3-class `EuroSAT/train.csv` split (`17,150` non-`Highway` patches). A filename-stem audit found that **`3,397 / 5,400`** (`62.9%`) of `eurosat` test patches and **`3,476 / 5,400`** (`64.4%`) of `eurosat-spatial` test patches matched pretraining filename stems (`4,406` and `4,539` matched 3-class `train + val`). Because of this overlap (and because filename stems alone do not establish pixel/footprint identity without image-hash verification), these 10-class probe scores **must not** be interpreted as zero-leakage generalization to unseen locations.

## Model Efficiency

Benchmarked on `64x64x3` patches:

| Metric | Value | Notes |
|---|---|---|
| Total Parameters | `1,223,427` (`1.22M`) | Includes 3-class `head` (`387` params) |
| Backbone Parameters | `1,223,040` (`1.22M`) | Excludes classification `head` |
| Backbone FLOPs (`64x64x3`) | `0.1695` GFLOPs | Backbone only (excludes head); `1 MAC = 2 FLOPs` (`FlopCounterMode`, registered ops) |
| Model Size (`model.safetensors`) | `4.67 MB` | `fp32` weights |
| CPU Latency (`batch=1`) | `3.31 ms` | 200 iters after 20 warmup |
| GPU Latency (`batch=1`, RTX 4050) | `3.62 ms` | 200 iters after 20 warmup |

## Training Details

- **Optimizer**: `AdamW` (`lr=3e-4`, `weight_decay=1e-4`)
- **Scheduler**: `CosineAnnealingLR` (`T_max=20`)
- **Epochs**: `20`, **Batch size**: `64`
- **Train augmentations**: Random horizontal flip, random vertical flip, `ColorJitter(0.1, 0.1, 0.1)`, normalization (`mean=0.5`, `std=0.5`)

## Usage

### Load from Hugging Face Hub

```python
from model import NanoGeoViT

model = NanoGeoViT.from_pretrained("shivakumarinduri/nanogeovit")
model.eval()
```

### Dataset Splits & Local Evaluation

1. Obtain the EuroSAT RGB dataset with `train.csv`, `validation.csv`, and `test.csv` (e.g. `apollo2506/eurosat-dataset` on Kaggle) and place it at `D:/nanogeovit/EuroSAT` (or pass `--data-root <path>`).
2. Install dependencies and run evaluation directly from `model.safetensors`, the Hugging Face repo ID (`shivakumarinduri/nanogeovit`), or a local `.pt` checkpoint:

```bash
pip install torch torchvision pillow numpy huggingface_hub safetensors
```

```bash
# Train (3-class LULC; saves checkpoints/nanogeovit_best.pt)
python train.py --data-root D:/nanogeovit/EuroSAT --epochs 20 --batch 64

# Validate & Test from Hugging Face Hub or local model.safetensors
python validate.py --ckpt shivakumarinduri/nanogeovit --data-root D:/nanogeovit/EuroSAT
python test.py --ckpt shivakumarinduri/nanogeovit --data-root D:/nanogeovit/EuroSAT

# Generate test-patch classification montage
python map.py --ckpt shivakumarinduri/nanogeovit --data-root D:/nanogeovit/EuroSAT

# Push safetensors + config.json + code to Hugging Face Hub
python push_to_hf.py --repo-id shivakumarinduri/nanogeovit
```

## Files

- `model.py` — `NanoGeoViT` with `PyTorchModelHubMixin` (`from_pretrained` / `push_to_hub`)
- `dataset.py` — `EuroSATLULC` dataset loader
- `train.py` — 3-class `NanoGeoViT` training loop
- `validate.py` — Validation metrics, confusion matrix, and unified checkpoint/HF loader
- `test.py` — Test metrics and confusion matrix
- `map.py` — Generates the test-patch classification montage `outputs/final_lulc_map.png`
- `cnn_baseline.py` — 4-stage `NanoGeoCNN` baseline trained on the same 3-class splits
- `nanogeovit_bench.py` — `geo-eval-harness` `BenchModel` wrapper (`NanoGeoViTWrapper`)
- `nanogeovit.yaml` / `nanogeovit_profile.yaml` — `geo-eval-harness` run and profile configs
- `push_to_hf.py` — Converts checkpoint to `safetensors` + `config.json` and pushes to Hugging Face Hub
- `paper.md` — Research paper draft with all experimental results and leakage audit
- `requirements.txt` — Python dependencies
- `checkpoints/nanogeovit_best.pt` — Trained `NanoGeoViT` weights (`model` state dict + `classes`)
- `checkpoints/nanogeocnn_best.pt` — Trained `NanoGeoCNN` baseline weights
- `outputs/final_lulc_map.png` — 3-panel test-patch classification comparison montage (`2,450` patches)
