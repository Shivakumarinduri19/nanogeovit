"""geo-eval-harness BenchModel wrapper for NanoGFM (multimodal RGB + Sentinel-2 + Sentinel-1 SAR)."""

from pathlib import Path
from typing import override

import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.models._input_units import InputUnit, detect_input_unit, to_rgb_display_scale
from geo_eval_harness.models._normalization import NormalizationStrategy
from geo_eval_harness.models.interface import BenchModel

from nanogfm import NanoGFM

# Band center wavelengths in micrometers (optical + Sentinel-1 C-band SAR)
_BAND_WAVELENGTH_UM = {
    "coastal": 0.443,
    "coastal_aerosol": 0.443,
    "b01": 0.443,
    "blue": 0.490,
    "b02": 0.490,
    "green": 0.560,
    "b03": 0.560,
    "red": 0.665,
    "b04": 0.665,
    "rededge1": 0.705,
    "red_edge_1": 0.705,
    "b05": 0.705,
    "rededge2": 0.740,
    "red_edge_2": 0.740,
    "b06": 0.740,
    "rededge3": 0.783,
    "red_edge_3": 0.783,
    "b07": 0.783,
    "nir": 0.842,
    "b08": 0.842,
    "nir08": 0.865,
    "red_edge_4": 0.865,
    "b8a": 0.865,
    "nir09": 0.945,
    "water_vapour": 0.945,
    "b09": 0.945,
    "cirrus": 1.375,
    "b10": 1.375,
    "swir16": 1.610,
    "swir_1": 1.610,
    "b11": 1.610,
    "swir22": 2.190,
    "swir_2": 2.190,
    "b12": 2.190,
    "vh": 54050.0,
    "vv": 54050.0,
}


class NanoGFMBench(BenchModel):
    """Multimodal, multi-resolution BenchModel wrapper for NanoGFM."""

    probe_input_size = 64

    def __init__(
        self,
        bands: list[BandSpec],
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
        weights_path: str = "checkpoints/nanogfm_benv2.pt",
    ) -> None:
        self.handles_own_normalization = (
            NormalizationStrategy(normalization) == NormalizationStrategy.MODEL_NATIVE
        )
        super().__init__(bands=bands, normalization=normalization)

        selected: list[int] = []
        wls: list[float] = []
        sar_local_idx: list[int] = []
        opt_local_idx: list[int] = []
        for idx, b in enumerate(bands):
            name = b.name.lower()
            wl = _BAND_WAVELENGTH_UM.get(name)
            if wl is None and getattr(b, "wavelength_nm", None):
                wl = float(b.wavelength_nm) / 1000.0
            if wl is not None:
                local_i = len(selected)
                selected.append(idx)
                wls.append(wl)
                if name in ("vh", "vv") or b.sensor == "s1":
                    sar_local_idx.append(local_i)
                else:
                    opt_local_idx.append(local_i)

        if not selected:
            raise BandCompatibilityError(
                f"NanoGFM found no supported bands in {[b.name for b in bands]}."
            )

        self._indices = selected
        self._opt_local = opt_local_idx
        self._sar_local = sar_local_idx
        self.register_buffer("_wavelengths", torch.tensor(wls, dtype=torch.float32), persistent=False)
        self._opt_unit = (
            detect_input_unit([bands[selected[i]] for i in opt_local_idx])
            if (self.handles_own_normalization and opt_local_idx)
            else None
        )

        self.backbone = NanoGFM()
        ckpt_path = Path(weights_path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path(__file__).resolve().parent / ckpt_path
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt["encoder"] if isinstance(ckpt, dict) and "encoder" in ckpt else ckpt
        self.backbone.load_state_dict(state)
        self.backbone.eval()

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        x = images[:, self._indices].clone().float()
        if self.handles_own_normalization:
            if self._opt_local and self._opt_unit is not None:
                xo = x[:, self._opt_local]
                if self._opt_unit == InputUnit.S2_DN:
                    x[:, self._opt_local] = ((xo / 3558.0).clamp(0.0, 1.5) - 0.5) / 0.5
                else:
                    x[:, self._opt_local] = (to_rgb_display_scale(xo, self._opt_unit) - 0.5) / 0.5
            if self._sar_local:
                x[:, self._sar_local] = ((x[:, self._sar_local] - (-16.0)) / 6.0).clamp(-3.0, 3.0)
        return self.backbone.forward_features(x, wavelengths=self._wavelengths)
