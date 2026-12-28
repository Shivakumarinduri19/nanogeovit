# NanoGeoViT: A 1.22M-Parameter Vision Transformer for Lightweight Land Use / Land Cover Classification on Satellite Imagery

**Author:** Shivakumar Induri  
**Code:** https://github.com/Shivakumarinduri19/nanogeovit  
**Weights:** https://huggingface.co/shivakumarinduri/nanogeovit  

---

## Abstract

Large geospatial foundation models often require hundreds of millions of parameters and substantial GPU memory, limiting their deployment on edge devices and resource-constrained workstations. We present **NanoGeoViT**, a compact 6-layer Vision Transformer (`1,223,427` total parameters including the `387`-parameter 3-class head; `1,223,040` backbone parameters; `4.67 MB` in `safetensors`; `0.1695` GFLOPs backbone compute per `64x64` RGB patch at `1 MAC = 2 FLOPs`) trained from scratch for 3-class Land Use / Land Cover (LULC) classification (`Water`, `Vegetation`, `Built-up`) on EuroSAT satellite imagery. On the held-out EuroSAT test split (`2,450` patches), NanoGeoViT achieves **96.20%** overall accuracy (`0.9218`–`0.9863` F1 across classes) while running at `3.31 ms` per patch on CPU and `13,187` samples/sec (`0.0478 GB` peak VRAM) in batched GPU inference on an NVIDIA RTX 4050 Laptop GPU. We also evaluate NanoGeoViT's frozen `128`-dimensional `[CLS]` representations on the 10-class `geo-eval-harness` benchmarks (`to_rgb_display_scale` + `(x - 0.5) / 0.5`), obtaining **84.48%** linear-probe accuracy on `eurosat` and **77.30%** on `eurosat-spatial`; however, an explicit overlap audit shows that `3,397 / 5,400` (`62.9%`) and `3,476 / 5,400` (`64.4%`) of those probe test patches appeared in the 3-class training split, so those probe scores do not represent zero-leakage generalization to unseen locations. All code, pinned weights, and evaluation scripts are released openly under the MIT license.

---

## 1. Introduction

Automated Land Use / Land Cover (LULC) mapping from Earth Observation (EO) imagery is a core task in environmental monitoring, urban planning, and water-resource management. While large pretrained Vision Transformers (ViTs) achieve strong transfer performance across remote-sensing benchmarks, their compute and memory footprints (`100M+` parameters, multi-gigabyte checkpoints) can be prohibitive for rapid local training, edge inference, and low-budget academic workflows.

In this work, we investigate how far a minimal, domain-trained ViT (`~1.22M` parameters) can go when trained directly on `64x64` RGB Sentinel-2 patches from EuroSAT:
1. We design **NanoGeoViT**, a 6-layer ViT operating on `8x8` patches (`64` spatial tokens + `1` `[CLS]` token) with embedding dimension `128` and `4` attention heads.
2. We evaluate both in-domain 3-class LULC classification (`Water`, `Vegetation`, `Built-up`) and out-of-distribution 10-class frozen-feature probing (`eurosat` and `eurosat-spatial`) using the open-source `geo-eval-harness` framework.
3. We release reproducible weights via `PyTorchModelHubMixin` (`safetensors` + `config.json`), pinned SHA-256 checksums, and a `BenchModel` wrapper for standardized leaderboard comparison.

---

## 2. Dataset & Task Formulation

We use the RGB EuroSAT dataset (`64x64` pixels, 3 channels). Following `dataset.py`, we map 9 of the 10 EuroSAT classes into 3 coarse LULC categories while excluding `Highway`:

| LULC Class | Index | EuroSAT Source Classes | Train | Validation | Test |
|---|---:|---|---:|---:|---:|
| **Water** | `0` | `River`, `SeaLake` | 3,850 | 1,100 | 550 |
| **Vegetation** | `1` | `AnnualCrop`, `PermanentCrop`, `Forest`, `HerbaceousVegetation`, `Pasture` | 9,450 | 2,700 | 1,350 |
| **Built-up** | `2` | `Industrial`, `Residential` | 3,850 | 1,100 | 550 |
| **Total** | | | **17,150** | **4,900** | **2,450** |

For standardized 10-class transfer evaluation in `geo-eval-harness`, we evaluate on both `eurosat` and `eurosat-spatial` (spatially disjoint splits), each comprising `16,200` training, `5,400` validation, and `5,400` test samples across all 10 EuroSAT classes.

---

## 3. Model Architecture & Training

### 3.1 NanoGeoViT Architecture

Given an input RGB image $x \in \mathbb{R}^{3 \times 64 \times 64}$:
1. **Patch Embedding (`PatchEmbed`)**: A `Conv2d(3, 128, kernel_size=8, stride=8)` projects $x$ into $N = (64 / 8)^2 = 64$ patch tokens of dimension $D = 128$.
2. **Class Token & Positional Embedding**: A learnable `[CLS]` token $\in \mathbb{R}^{1 \times 128}$ is prepended, and a learnable positional embedding $\in \mathbb{R}^{65 \times 128}$ (initialized with truncated normal, $\sigma = 0.02$) is added.
3. **Transformer Encoder**: $L = 6$ pre-norm `TransformerBlock` layers, each consisting of `LayerNorm(128)`, `MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.1)`, residual connection, `LayerNorm(128)`, and a 2-layer `GELU` MLP with expansion ratio `4` (`128 -> 512 -> 128`, dropout `0.1`).
4. **Feature & Classification Heads**: The `[CLS]` token after the final block is normalized via `LayerNorm(128)` to yield a `128`-d embedding (`forward_features`), which is passed to `Linear(128, 3)` for 3-class LULC logits.

The complete model contains **1,223,427** total trainable parameters (`1,223,040` backbone parameters + `387` parameters in the 3-class `head`; `4.67 MB` as `model.safetensors`).

### 3.2 Training Setup

NanoGeoViT is trained from scratch for `20` epochs with batch size `64` on an NVIDIA GeForce RTX 4050 Laptop GPU (`torch 2.11.0+cu128`):
- **Optimizer**: `AdamW` ($\text{lr} = 3 \times 10^{-4}$, weight decay $= 10^{-4}$)
- **Scheduler**: `CosineAnnealingLR` ($T_{\max} = 20$)
- **Loss**: Cross-entropy (`F.cross_entropy`)
- **Augmentations (Train)**: Random horizontal flip, random vertical flip, `ColorJitter(0.1, 0.1, 0.1)`, normalization ($\mu = 0.5, \sigma = 0.5$ per channel)
- **Checkpointing**: Best validation-accuracy weights saved to `checkpoints/nanogeovit_best.pt`.

---

## 4. Experimental Results

### 4.1 3-Class LULC Test Performance (`2,450` samples)

Evaluated on the held-out EuroSAT test split (`test.py`), NanoGeoViT achieves **96.20%** overall accuracy (`2,357 / 2,450`):

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Water | 550 | 0.9447 | 0.9000 | 0.9218 |
| Vegetation | 1,350 | 0.9573 | 0.9793 | 0.9681 |
| Built-up | 550 | 0.9908 | 0.9818 | 0.9863 |
| **Overall** | **2,450** | — | — | **0.9620 (Acc)** |

**Confusion Matrix (rows = true, columns = predicted):**

| | Water | Vegetation | Built-up |
|---|---:|---:|---:|
| **Water** | 495 | 54 | 1 |
| **Vegetation** | 24 | 1,322 | 4 |
| **Built-up** | 5 | 5 | 540 |

The primary error mode is `Water` patches misclassified as `Vegetation` (`54 / 550`), likely due to vegetated riverbanks in narrow `River` tiles, while `Built-up` achieves `0.9863` F1.

### 4.2 Standardized 10-Class `geo-eval-harness` Benchmark & Leakage Audit

**Probe Protocol:** We freeze NanoGeoViT and extract `128`-d `[CLS]` embeddings using `geo-eval-harness` (`seed=0`, `64x64` RGB, `model_native` display-scale normalization via `to_rgb_display_scale` followed by `(x - 0.5) / 0.5`). Both `eurosat` and `eurosat-spatial` use `16,200` train, `5,400` validation, and `5,400` test patches across 10 classes. We evaluate:
1. **`knn5`**: 5-nearest-neighbor classification over frozen embeddings.
2. **`linear`**: L2-regularized logistic regression sweeping `40` log-spaced `C` values in `[10^-6, 10^4]`, selecting `C` on validation (`best_c = 3070.29` for `eurosat`, `0.4375` for `eurosat-spatial`), refitting on `train + val` (`merge_val=True`), and evaluating on `test` with `200` bootstrap samples for 95% confidence intervals. The `geo-eval-harness` test splits were never used for model or probe hyperparameter selection.

| Dataset | `knn5` Accuracy (95% CI) | `linear` Probe Accuracy (95% CI) |
|---|---:|---:|
| `eurosat` | 0.8135 (`[0.8016, 0.8254]`) | 0.8448 (`[0.8340, 0.8546]`) |
| `eurosat-spatial` | 0.7278 (`[0.7124, 0.7383]`) | 0.7730 (`[0.7618, 0.7854]`) |

**Train–Test Overlap (Data Leakage) Audit:** Because `NanoGeoViT` was pretrained on the 3-class `EuroSAT/train.csv` split (`17,150` non-`Highway` patches) before being probed on `geo-eval-harness`, we audited filename-stem overlap between the 3-class pretraining set and the 10-class probe test sets:
- `eurosat` test (`5,400` patches): **`3,397`** (`62.9%`) matched 3-class training filename stems (`4,406` matched 3-class `train + val`).
- `eurosat-spatial` test (`5,400` patches): **`3,476`** (`64.4%`) matched 3-class training filename stems (`4,539` matched 3-class `train + val`).

Filename-stem matches alone do not establish pixel or geographic-footprint identity without image-hash verification against the `.tif` archive. Even so, this overlap means the `7.18`-percentage-point difference (`0.8448` vs. `0.7730`) reflects a difference between the two probe benchmarks rather than zero-leakage generalization to unseen geographic locations.

### 4.3 Compute Cost & Inference Latency

Measured on `64x64x3` inputs using pure PyTorch (`batch=1`, 200 iterations after 20 warmup iterations) and `geo-eval-harness` (`flops` and `profile`, `batch=64`). FLOPs are counted using `torch.utils.flop_counter.FlopCounterMode` with the convention **1 multiply–add = 2 FLOPs** (registered operators only) and measure the **backbone only** (excluding the classification/probe head; the 10-class linear probe adds `2.56e-6` GFLOPs):

| Metric | Value | Scope |
|---|---|---|
| Total Parameters | `1,223,427` (`1.22M`) | Backbone + 3-class `head` (`387` params) |
| Backbone Parameters | `1,223,040` (`1.22M`) | Excludes classification `head` |
| Model Size (`model.safetensors`) | `4.67 MB` | `fp32` weights |
| Backbone FLOPs (`64x64x3`) | `0.1695` GFLOPs | Excludes head (`1 MAC = 2 FLOPs`) |
| Single-Patch Latency (`batch=1`, CPU) | `3.31 ms` | Full `NanoGeoViT` (`200` iters) |
| Single-Patch Latency (`batch=1`, RTX 4050 GPU) | `3.62 ms` | Full `NanoGeoViT` (`200` iters) |
| Batched Throughput (`batch=64`, CPU) | `1,235.3` samples/sec (`51.00 ms` p50) | Backbone encoder (`profile.json`) |
| Batched Throughput (`batch=64`, RTX 4050 GPU) | `13,187.4` samples/sec (`4.70 ms` p50) | Backbone encoder (`profile.json`) |
| Peak GPU Memory (`batch=64`) | `0.0478 GB` (~`49 MB`) | Backbone encoder (`profile.json`) |

### 4.4 Comparison Against a CNN Baseline (`NanoGeoCNN`)

To compare Vision Transformer vs. convolutional architectures under identical training conditions, we train a 4-stage residual CNN (`NanoGeoCNN` in `cnn_baseline.py`, `64 -> 128 -> 256 -> 256` channels, `AdaptiveAvgPool2d`, `Linear(256, 3)`) from scratch on the exact same 3-class EuroSAT splits (`17,150` train / `4,900` val / `2,450` test), augmentations, and 20-epoch `AdamW` + `CosineAnnealingLR` schedule:

| Model | Total Params | Backbone Params | GFLOPs (`64x64x3`) | Val Acc | Test Acc | CPU Latency (`batch=1`) | GPU Latency (`batch=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NanoGeoViT** | **1,223,427** | **1,223,040** | **0.1695** | 0.9633 | 0.9620 | **3.31 ms** | 3.62 ms |
| **NanoGeoCNN** | 2,472,515 | 2,471,744 | 1.7170 | **0.9906** | **0.9927** | 20.55 ms | **2.27 ms** |

`NanoGeoCNN` achieves higher 3-class accuracy (`99.27%` vs. `96.20%`) when trained from scratch on `17,150` patches due to convolutional spatial inductive bias, and is faster per-patch on GPU (`2.27 ms` vs. `3.62 ms`). Conversely, `NanoGeoViT` uses `2.0x` fewer parameters, `10.1x` fewer FLOPs (`1 MAC = 2 FLOPs`), and is `6.2x` faster on CPU (`3.31 ms` vs. `20.55 ms`).

---

## 5. Limitations & Future Work

1. **Coarse Supervision**: Pretraining on 3 merged classes limits zero-shot/linear-probe separability across fine-grained 10-class or multi-dataset land-cover taxonomies; training with 10-class supervision or self-supervised objectives (e.g., masked patch modeling) is a natural next step.
2. **RGB-Only & Fixed Resolution**: Current weights accept `64x64` 3-band RGB inputs. Extending `PatchEmbed` to 13-band Sentinel-2 (`EuroSATallBands`) and interpolating positional embeddings for larger tiles (`224x224`) would broaden applicability.
3. **Dense Segmentation**: Reshaping the `64` spatial tokens (`8x8x128`) with a lightweight convolutional or FPN decoder would enable pixel-level LULC segmentation benchmarks.

---

## 6. Reproducibility

```python
from model import NanoGeoViT

model = NanoGeoViT.from_pretrained("shivakumarinduri/nanogeovit")
model.eval()
```

Pinned Hugging Face revision: `90f361174ad5ec366d56e8f01734a0f4501e7011` (`model.safetensors` SHA-256: `a4915c1eee63b5f0ef2f986c70c6559822b28395e9b9575bca07f1714e8ba7f6`).
