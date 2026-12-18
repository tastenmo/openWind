"""Multi-key multi-key whistle design pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .geometry import PipeGeometry, TaperedBoreGeometry, WhistleGeometryFactory
from .cma_optimizer import (
    BIPOPGenerationProgress,
    BIPOPOptimizationResult,
    CMAAlgorithmConfig,
    run_bipop_optimization,
)
from .keys import SUPPORTED_KEYS, WhistleKeyConfig, inner_radius_m, pipe_length_m, scale_mouthpiece_length_m
from .optimize_bore import LengthEndholeOptimizationResult, optimize_length_endhole
from .optimize_toneholes import optimize_toneholes
from .optimizer import DEFAULT_CHIMNEY_HEIGHT_M, ToneholeLayout, ToneholeOptimizationResult
from .tuning import IRISH_FOLK_HYBRID, TuningProfile


@dataclass
class FinalWhistleDesign:
    """Serializable output of the design stages."""

    key_name: str
    temperament_name: str
    bore: TaperedBoreGeometry
    holes: ToneholeLayout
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
                    "r_outer_m": h.r_outer_m,
                    "r_inner_m": h.r_inner_m,
                    "wall_thickness_m": h.wall_thickness_m,
                }
                for h in self.holes.holes
            ],
            "metadata": self.metadata,
        }


class WhistleDesignPipeline:
    """Orchestrate bore, tonehole and CMA stages for any supported key."""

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
        self.bipop_result: BIPOPOptimizationResult | None = None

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

    def run_bipop_optimization(
        self,
        bore: TaperedBoreGeometry,
        holes: ToneholeLayout,
        config: CMAAlgorithmConfig | None = None,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[BIPOPGenerationProgress], None] | None = None,
    ) -> BIPOPOptimizationResult:
        """Run one complete seeded BIPOP search and validate its snapped Pareto front."""
        config = config or CMAAlgorithmConfig()
        self.bipop_result = run_bipop_optimization(
            bore,
            holes,
            key_config=self.key_config,
            tuning=self.temperament,
            mouthpiece=self.mouthpiece,
            config=config,
            temperature=self.geometry_factory.temperature,
            notes=notes,
            progress_callback=progress_callback,
        )
        return self.bipop_result

    def finalize(self, bore: TaperedBoreGeometry, holes: ToneholeLayout) -> FinalWhistleDesign:
        if (
            self.tonehole_result is not None
            and holes is self.tonehole_result.layout
            and bore != self.tonehole_result.bore
        ):
            raise ValueError("Use tonehole_result.bore after Stage 2, not the Stage 1 bore.")
        if (
            self.bipop_result is not None
            and holes is self.bipop_result.layout
            and bore != self.bipop_result.bore
        ):
            raise ValueError("Use bipop_result.bore when finalizing the optimized layout.")
        return FinalWhistleDesign(
            key_name=self.key_config.name,
            temperament_name=self.temperament.name,
            bore=bore,
            holes=holes,
            metadata={
                "root_note": self.key_config.root_note,
                "mouthpiece_name": self.mouthpiece.name,
            },
        )
