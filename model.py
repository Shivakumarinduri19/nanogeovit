"""NanoGeoViT model definition with Hugging Face Hub support."""

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 64, patch: int = 8, in_ch: int = 3, dim: int = 128):
        super().__init__()
        self.n = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                  # (B, dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, dim)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: int = 4, drop: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class NanoGeoViT(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/Shivakumarinduri19/nanogeovit",
    license="mit",
):
    """Lightweight Vision Transformer for 3-class EuroSAT LULC classification."""

    def __init__(
        self,
        img_size: int = 64,
        patch: int = 8,
        in_ch: int = 3,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        mlp_ratio: int = 4,
        num_classes: int = 3,
        drop: float = 0.1,
    ):
        super().__init__()
        self.patch = PatchEmbed(img_size, patch, in_ch, dim)
        n_patches = (img_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x)
        B = x.size(0)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))
