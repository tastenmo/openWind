"""Three-stage multi-key whistle design pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .geometry import PipeGeometry, TaperedBoreGeometry, UndercutTonehole, WhistleGeometryFactory
from .cma_optimizer import (
    CMAAlgorithmConfig, CMAGenerationProgress, CMAGeometryOptimizer, CMAOptimizationResult,
)
from .keys import SUPPORTED_KEYS, WhistleKeyConfig, inner_radius_m, pipe_length_m, scale_mouthpiece_length_m
from .optimize_bore import LengthEndholeOptimizationResult, optimize_length_endhole
from .optimize_toneholes import optimize_toneholes
from .optimize_undercut import UndercutOptimizationResult, optimize_undercut
from .optimizer import DEFAULT_CHIMNEY_HEIGHT_M, ToneholeLayout, ToneholeOptimizationResult
from .tuning import IRISH_FOLK_HYBRID, TuningProfile


@dataclass
class FinalWhistleDesign:
    """Serializable output of all three design stages."""

    key_name: str
    temperament_name: str
    bore: TaperedBoreGeometry
    holes: ToneholeLayout
    undercut: UndercutOptimizationResult
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_name": self.key_name,
            "temperament": self.temperament_name,
            "bore": {"name": self.bore.name, "segments": [list(p) for p in self.bore.segments]},
            "holes": [
                {
                    "label": h.label,
                    "position_m": h.position_m,
                    "diameter_m": h.diameter_m,
                    "chimney_height_m": h.chimney_height_m,
                    "bevel_deg": h.bevel_deg,
                    "bevel_side": h.bevel_side,
                    "radius_in_m": h.radius_in_m,
                    "radius_out_m": h.radius_out_m,
                }
                for h in self.holes.holes
            ],
            "metadata": self.metadata,
        }


class WhistleDesignPipeline:
    """Orchestrate bore, tonehole and undercut stages for any supported key."""

    def __init__(
        self,
        key_name: str,
        temperament: TuningProfile = IRISH_FOLK_HYBRID,
        data_dir: Path | None = None,
        mouthpiece_name: str = "MouthpieceDN16V2",
        optimize_endhole: bool = True,
    ) -> None:
        if key_name not in SUPPORTED_KEYS:
            raise KeyError(f"Unsupported key {key_name!r}; choose from {sorted(SUPPORTED_KEYS)}.")
        self.key_config: WhistleKeyConfig = SUPPORTED_KEYS[key_name]
        self.temperament = temperament
        self.geometry_factory = WhistleGeometryFactory(data_dir=data_dir) if data_dir else WhistleGeometryFactory()
        self.mouthpiece = self.geometry_factory.load_mouthpiece(mouthpiece_name)
        self.optimize_endhole = optimize_endhole
        self.bore_result: LengthEndholeOptimizationResult | None = None
        self.tonehole_result: ToneholeOptimizationResult | None = None
        self.undercut_result: UndercutOptimizationResult | None = None
        self.cma_result: CMAOptimizationResult | None = None
        self._cma_optimizer: CMAGeometryOptimizer | None = None
        self._cma_inputs: dict[str, Any] | None = None

    def run_stage_1_length_endhole_optimization(
        self, starting_bore_radius_m: float | None = None
    ) -> TaperedBoreGeometry:
        self.bore_result = optimize_length_endhole(
            self.key_config,
            self.mouthpiece,
            starting_bore_radius_m=starting_bore_radius_m,
            optimize_endhole=self.optimize_endhole,
        )
        return self.bore_result.bore

    def run_stage_2_tonehole_optimization(
        self, bore: TaperedBoreGeometry, *, chimney_height_m: float = DEFAULT_CHIMNEY_HEIGHT_M
    ) -> ToneholeLayout:
        """Fit holes and length; the final bore is stored in ``tonehole_result.bore``."""
        self.tonehole_result = optimize_toneholes(
            self.key_config,
            bore,
            self.temperament,
            mouthpiece=self.mouthpiece,
            chimney_height_m=chimney_height_m,
        )
        return self.tonehole_result.layout

    def run_cma_refinement(
        self,
        bore: TaperedBoreGeometry,
        holes: ToneholeLayout,
        config: CMAAlgorithmConfig | None = None,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[int, float, int], None] | None = None,
        *,
        resume: bool = False,
        diagnostics_callback: Callable[[CMAGenerationProgress], None] | None = None,
        resume_sigma: float | None = None,
    ) -> CMAOptimizationResult:
        """Refine geometry, optionally continuing the strategy held by this pipeline."""
        config = config or CMAAlgorithmConfig()
        inputs = {
            "key": asdict(self.key_config), "tuning": asdict(self.temperament),
            "bore": asdict(bore), "holes": asdict(holes),
            "mouthpiece": asdict(self.mouthpiece),
            "temperature": self.geometry_factory.temperature, "config": asdict(config),
        }
        if resume and self._cma_optimizer is not None and inputs != self._cma_inputs:
            raise ValueError("CMA seed or configuration changed; use resume=False to restart.")
        if not resume or self._cma_optimizer is None:
            self._cma_optimizer = CMAGeometryOptimizer(
                self.key_config,
                self.temperament,
                bore,
                holes,
                temperature=self.geometry_factory.temperature,
                mouthpiece=self.mouthpiece,
                config=config,
            )
            self._cma_inputs = inputs
        self.cma_result = self._cma_optimizer.optimize(
            notes=notes, progress_callback=progress_callback, resume=resume,
            diagnostics_callback=diagnostics_callback, resume_sigma=resume_sigma,
        )
        return self.cma_result

    def run_stage_3_undercut_optimization(
        self,
        bore: TaperedBoreGeometry,
        holes: ToneholeLayout,
        bevel_deg: float | None = None,
    ) -> FinalWhistleDesign:
        if (
            self.tonehole_result is not None
            and holes is self.tonehole_result.layout
            and bore != self.tonehole_result.bore
        ):
            raise ValueError("Use tonehole_result.bore after Stage 2, not the Stage 1 bore.")
        if (
            self.cma_result is not None
            and holes is self.cma_result.layout
            and bore != self.cma_result.bore
        ):
            raise ValueError("Use cma_result.bore when finalizing the optimized layout.")
        cma_result = self.cma_result if (
            self.cma_result is not None and holes is self.cma_result.layout
        ) else None
        if cma_result is not None and bevel_deg is None:
            self.undercut_result = UndercutOptimizationResult(holes)
        else:
            self.undercut_result = optimize_undercut(
                holes, bevel_deg=0.0 if bevel_deg is None else bevel_deg
            )
        return FinalWhistleDesign(
            key_name=self.key_config.name,
            temperament_name=self.temperament.name,
            bore=bore,
            holes=self.undercut_result.layout,
            undercut=self.undercut_result,
            metadata={
                "root_note": self.key_config.root_note,
                "mouthpiece_name": self.mouthpiece.name,
                "endhole_optimized": self.optimize_endhole or (
                    cma_result is not None
                    and cma_result.dna.endhole_radius_m is not None
                ),
            },
        )
