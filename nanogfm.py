"""NanoGFM: Multimodal, multi-resolution, multitask Nano Geospatial Foundation Model (~1.25M params).

Supports arbitrary band sets (3-band RGB, 10/13-band Sentinel-2, etc.) via wavelength-conditioned
patch embedding, dynamic 2D positional interpolation, and both vector + spatial feature outputs.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Default wavelengths in micrometers (um)
RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)
S2_13_WAVELENGTHS_UM = (
    0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783,
    0.842, 0.865, 0.945, 1.375, 1.610, 2.190,
)


class WavelengthPatchEmbed(nn.Module):
    """Band-agnostic patch embedding conditioned on channel center wavelengths (in micrometers)."""

    def __init__(self, patch: int = 8, dim: int = 128):
        super().__init__()
        self.patch = patch
        self.dim = dim
        self.spatial_proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        self.wl_mlp = nn.Sequential(
            nn.Linear(1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim * 2),
        )

    def forward(self, x: torch.Tensor, wavelengths: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """
        Args:
            x: (B, C, H, W)
            wavelengths: (C,) tensor of center wavelengths in micrometers
        Returns:
            tokens: (B, N, dim), gh: int, gw: int
        """
        B, C, H, W = x.shape
        gh, gw = H // self.patch, W // self.patch
        # Per-channel spatial projection: (B*C, 1, H, W) -> (B, C, dim, gh, gw)
        feat = self.spatial_proj(x.reshape(B * C, 1, H, W))
        feat = feat.view(B, C, self.dim, gh, gw)

        # Wavelength FiLM conditioning: (C, 2*dim) -> scale, shift
        wl = torch.log(wavelengths.to(x.device, x.dtype).clamp_min(0.1)).unsqueeze(-1)
        film = self.wl_mlp(wl).view(1, C, 2, self.dim, 1, 1)
        gamma, beta = film[:, :, 0], film[:, :, 1]
        feat = feat * (1.0 + gamma) + beta

        # Aggregate across bands (mean invariant to band count)
        tokens = feat.mean(dim=1).flatten(2).transpose(1, 2)  # (B, gh*gw, dim)
        return tokens, gh, gw


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: int = 4, drop: float = 0.0):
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
        return x + self.mlp(self.norm2(x))


class NanoGFM(nn.Module):
    """Multimodal, multi-resolution, multitask Nano Geospatial Foundation Model."""

    def __init__(
        self,
        base_grid: int = 8,
        patch: int = 8,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        mlp_ratio: int = 4,
        drop: float = 0.0,
    ):
        super().__init__()
        self.patch_size = patch
        self.base_grid = base_grid
        self.dim = dim
        self.patch = WavelengthPatchEmbed(patch=patch, dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + base_grid * base_grid, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def _interp_pos(self, gh: int, gw: int) -> torch.Tensor:
        cls_pos = self.pos[:, :1]
        if gh == self.base_grid and gw == self.base_grid:
            return self.pos
        grid_pos = self.pos[:, 1:].transpose(1, 2).reshape(1, self.dim, self.base_grid, self.base_grid)
        grid_pos = F.interpolate(grid_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        grid_pos = grid_pos.flatten(2).transpose(1, 2)
        return torch.cat([cls_pos, grid_pos], dim=1)

    def encode(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor | None = None,
        mask_ratio: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int]:
        """Encode full or randomly masked patches (for MAE pretraining)."""
        if wavelengths is None:
            wavelengths = torch.tensor(RGB_WAVELENGTHS_UM[: x.size(1)], device=x.device, dtype=x.dtype)
        tokens, gh, gw = self.patch(x, wavelengths)
        pos = self._interp_pos(gh, gw)
        tokens = tokens + pos[:, 1:]

        mask = ids_restore = None
        if mask_ratio > 0.0:
            B, N, D = tokens.shape
            len_keep = max(1, int(N * (1.0 - mask_ratio)))
            noise = torch.rand(B, N, device=x.device)
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)
            ids_keep = ids_shuffle[:, :len_keep]
            tokens = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
            mask = torch.ones(B, N, device=x.device)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

        cls = (self.cls + pos[:, :1]).expand(x.size(0), -1, -1)
        x_seq = torch.cat([cls, tokens], dim=1)
        for blk in self.blocks:
            x_seq = blk(x_seq)
        x_seq = self.norm(x_seq)
        return x_seq, mask, ids_restore, gh, gw

    def forward_features(self, x: torch.Tensor, wavelengths: torch.Tensor | None = None) -> torch.Tensor:
        """Return (B, dim) vector embedding for classification probes."""
        x_seq, _, _, _, _ = self.encode(x, wavelengths=wavelengths, mask_ratio=0.0)
        return 0.5 * (x_seq[:, 0] + x_seq[:, 1:].mean(dim=1))

    def forward_spatial_features(
        self, x: torch.Tensor, wavelengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return (B, dim, H/P, W/P) spatial feature map for segmentation heads."""
        x_seq, _, _, gh, gw = self.encode(x, wavelengths=wavelengths, mask_ratio=0.0)
        return x_seq[:, 1:].transpose(1, 2).reshape(x.size(0), self.dim, gh, gw)


class NanoGFMMAE(nn.Module):
    """Masked Autoencoder wrapper for self-supervised multimodal pretraining."""

    def __init__(self, encoder: NanoGFM, dec_dim: int = 96, dec_depth: int = 2, dec_heads: int = 4):
        super().__init__()
        self.encoder = encoder
        self.enc_to_dec = nn.Linear(encoder.dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.dec_pos = nn.Parameter(torch.zeros(1, 1 + encoder.base_grid ** 2, dec_dim))
        nn.init.trunc_normal_(self.dec_pos, std=0.02)
        self.dec_blocks = nn.ModuleList(
            [TransformerBlock(dec_dim, dec_heads, mlp_ratio=4, drop=0.0) for _ in range(dec_depth)]
        )
        self.dec_norm = nn.LayerNorm(dec_dim)
        # Predict per-channel patch pixels conditioned on wavelength
        p = encoder.patch_size
        self.wl_pred = nn.Linear(1, dec_dim)
        self.pred_head = nn.Linear(dec_dim, p * p)

    def _interp_dec_pos(self, gh: int, gw: int) -> torch.Tensor:
        cls_pos = self.dec_pos[:, :1]
        d = self.dec_pos.size(-1)
        bg = self.encoder.base_grid
        if gh == bg and gw == bg:
            return self.dec_pos
        gp = self.dec_pos[:, 1:].transpose(1, 2).reshape(1, d, bg, bg)
        gp = F.interpolate(gp, size=(gh, gw), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
        return torch.cat([cls_pos, gp], dim=1)

    def forward_loss(
        self, x: torch.Tensor, wavelengths: torch.Tensor, mask_ratio: float = 0.75
    ) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.encoder.patch_size
        latent, mask, ids_restore, gh, gw = self.encoder.encode(
            x, wavelengths=wavelengths, mask_ratio=mask_ratio
        )
        assert mask is not None and ids_restore is not None

        dec_x = self.enc_to_dec(latent)
        mask_tokens = self.mask_token.expand(B, ids_restore.size(1) + 1 - dec_x.size(1), -1)
        dec_no_cls = torch.cat([dec_x[:, 1:], mask_tokens], dim=1)
        dec_no_cls = torch.gather(
            dec_no_cls, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, dec_x.size(-1))
        )
        dec_seq = torch.cat([dec_x[:, :1], dec_no_cls], dim=1) + self._interp_dec_pos(gh, gw)
        for blk in self.dec_blocks:
            dec_seq = blk(dec_seq)
        dec_tokens = self.dec_norm(dec_seq[:, 1:])  # (B, N, dec_dim)

        # Wavelength-conditioned per-band pixel reconstruction
        wl = torch.log(wavelengths.to(x.device, x.dtype).clamp_min(0.1)).unsqueeze(-1)
        wl_emb = self.wl_pred(wl).view(1, C, 1, -1)  # (1, C, 1, dec_dim)
        pred = self.pred_head(dec_tokens.unsqueeze(1) + wl_emb)  # (B, C, N, p*p)

        # Target patches normalized per patch-channel
        target = x.unfold(2, p, p).unfold(3, p, p)  # (B, C, gh, gw, p, p)
        target = target.reshape(B, C, gh * gw, p * p)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()

        loss = ((pred - target) ** 2).mean(dim=(1, 3))  # (B, N)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
