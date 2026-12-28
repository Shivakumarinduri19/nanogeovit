"""geo-eval-harness BenchModel wrapper for NanoGeoViT."""

from pathlib import Path
from typing import override

import torch

from geo_eval_harness.datasets.base import BandSpec
from geo_eval_harness.models._input_units import detect_input_unit, to_rgb_display_scale
from geo_eval_harness.models._normalization import NormalizationStrategy
from geo_eval_harness.models.interface import BenchModel

from model import NanoGeoViT


class NanoGeoViTWrapper(BenchModel):
    """Wraps NanoGeoViT as a frozen 128-d feature extractor for geo-eval-harness."""

    probe_input_size = 64

    def __init__(
        self,
        bands: list[BandSpec],
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
        weights_path: str | None = None,
        repo_id: str | None = None,
    ) -> None:
        self.handles_own_normalization = (
            NormalizationStrategy(normalization) == NormalizationStrategy.MODEL_NATIVE
        )
        super().__init__(bands=bands, normalization=normalization)
        if self.num_channels != 3:
            raise ValueError(f"NanoGeoViT expects 3 RGB channels, got {self.num_channels}.")
        if weights_path is not None and repo_id is not None:
            raise ValueError("Specify either weights_path or repo_id, not both.")
        self._unit = (
            detect_input_unit(bands) if self.handles_own_normalization else None
        )

        if repo_id is not None:
            self.backbone = NanoGeoViT.from_pretrained(repo_id)
        else:
            self.backbone = NanoGeoViT()
            resolved = weights_path or "checkpoints/nanogeovit_best.pt"
            ckpt_path = Path(resolved)
            if not ckpt_path.is_absolute():
                ckpt_path = Path(__file__).resolve().parent / ckpt_path
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self.backbone.load_state_dict(state_dict)

        self.backbone.eval()

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        if self._unit is not None:
            images = (to_rgb_display_scale(images, self._unit) - 0.5) / 0.5
        return self.backbone.forward_features(images)
