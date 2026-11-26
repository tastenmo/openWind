"""Genetic refinement of whistle bore and tonehole geometry."""

from __future__ import annotations

import os
import sys
import json
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks

from .geometry import (
    DEFAULT_TEMPERATURE,
    DEFAULT_DATA_DIR,
    MAX_BEVEL_DEG,
    MouthpieceGeometry,
    TaperedBoreGeometry,
    UndercutTonehole,
    WhistleGeometryFactory,
    WhistleInstrument,
)
from .keys import WhistleKeyConfig
from .optimizer import (
    ACTIVE_HOLE_LABELS,
    MAX_HOLE_DIAMETER_M,
    MIN_ADJACENT_HOLE_SPACINGS_M,
    MIN_BOTTOM_END_DISTANCE_M,
    MIN_HOLE_DIAMETER_M,
    ROOT_TUNING_TOLERANCE_CENTS,
    OpenWInDToneholeModel,
    ToneholeLayout,
)
from .resonances import resonance_peak_rows
from .genetic_winners import WinnerArchive
from .pareto import pareto_order, pareto_select
from .tuning import (
    DEGREE_LABELS,
    SECOND_REGISTER_FINGERINGS,
    TuningProfile,
    generate_key_frequencies,
)

MISSING_UPPER_RESONANCE_COST_CENTS = 1200.0
GEOMETRY_RESOLUTION_M = 1e-4
BEVEL_RESOLUTION_DEG = 5.0
ROOT_ERROR_WEIGHT = 10.0
MIN_BORE_RADIUS_M = 0.004
MAX_BORE_RADIUS_M = 0.0065
MIN_ENDHOLE_RADIUS_M = 0.003
MAX_ENDHOLE_RADIUS_M = 0.0065


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} in genetic run log.")


def _write_run_log(directory: Path, payload: dict[str, Any]) -> Path:
    serialized = json.dumps(payload, default=_json_value, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.json"
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".ga-run-", suffix=".tmp", delete=False,
        ) as file:
            temporary = file.name
            file.write(serialized)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return path


def _normalized_note_weights(
    notes: Sequence[str], root_weight: float,
) -> dict[str, float]:
    if not notes:
        raise ValueError("At least one note is required.")
    register_weights = {"Degree_1": 0.6, "Octave_Degree_1": 0.4}
    roots = {
        note: "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
        for note in notes
    }
    note_weights = {
        note: root_weight if note == roots[note] else 1.0
        for note in notes
    }
    totals = {
        root: sum(note_weights[note] for note in notes if roots[note] == root)
        for root in set(roots.values())
    }
    register_total = sum(register_weights[root] for root in totals)
    return {
        note: float(
            register_weights[roots[note]] / register_total
            * note_weights[note] / totals[roots[note]]
        )
        for note in notes
    }


def normalized_pitch_costs(errors: dict[str, float]) -> dict[str, float]:
    """Per-note weighted mean squared costs, with 60/40 registers and 10x roots."""
    weights = _normalized_note_weights(list(errors), ROOT_ERROR_WEIGHT)
    return {note: float(weights[note] * error ** 2) for note, error in errors.items()}


def normalized_q_rewards(
    q_factors: dict[str, float | None], *, weight: float = 1.0, scale: float = 40.0,
) -> dict[str, float]:
    """Bounded higher-Q rewards, with equal notes within 60/40 registers."""
    if not np.isfinite(weight) or weight < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Q reward weight must be nonnegative and scale must be positive.")
    weights = _normalized_note_weights(list(q_factors), 1.0)
    rewards = {}
    for note, q in q_factors.items():
        if q is not None and (not np.isfinite(q) or q <= 0):
            raise ValueError("Resolved Q must be finite and positive.")
        rewards[note] = 0.0 if q is None else float(
            weight * weights[note] * (1.0 / (1.0 + scale / q))
        )
    return rewards


@dataclass(frozen=True)
class GeneticAlgorithmConfig:
    """Controls the search; bore-radius fraction scales search variation."""

    population_size: int = 20
    generations: int = 10
    elite_count: int = 2
    crossover_rate: float = 0.8
    mutation_rate: float = 0.15
    mutation_scale: float = 0.08
    bore_radius_variation_fraction: float = 0.20
    random_seed: int | None = None
    retune_closed_root: bool = True
    include_second_register: bool = False
    optimize_endhole: bool = False
    optimize_bevel: bool = True
    independent_hole_geometry: bool = False
    max_outer_diameter_m: float = 0.016
    minimum_wall_m: float = 0.0009
    q_reward_weight: float = 0.0
    q_reward_scale: float = 40.0
    root_relative_q: bool = False
    workers: int | None = None
    winner_directory: Path | str | None = DEFAULT_DATA_DIR / "ga-winners"
    logbook_directory: Path | str | None = None
    local_refinement_passes: int = 0
    pareto: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.population_size, int) or isinstance(self.population_size, bool):
            raise ValueError("population_size must be an integer.")
        if not isinstance(self.generations, int) or isinstance(self.generations, bool):
            raise ValueError("generations must be an integer.")
        if not isinstance(self.elite_count, int) or isinstance(self.elite_count, bool):
            raise ValueError("elite_count must be an integer.")
        if (
            not isinstance(self.local_refinement_passes, int)
            or isinstance(self.local_refinement_passes, bool)
            or self.local_refinement_passes < 0
        ):
            raise ValueError("local_refinement_passes must be a nonnegative integer.")
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4.")
        if self.generations < 1:
            raise ValueError("generations must be positive.")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be between 1 and population_size - 1.")
        for name, value in (
            ("crossover_rate", self.crossover_rate),
            ("mutation_rate", self.mutation_rate),
            ("mutation_scale", self.mutation_scale),
        ):
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1].")
        if (
            not np.isfinite(self.bore_radius_variation_fraction)
            or not 0.0 <= self.bore_radius_variation_fraction < 1.0
        ):
            raise ValueError("bore_radius_variation_fraction must be within [0, 1).")
        if self.random_seed is not None and (
            not isinstance(self.random_seed, int)
            or isinstance(self.random_seed, bool)
            or self.random_seed < 0
        ):
            raise ValueError("random_seed must be a nonnegative integer or None.")
        if self.root_relative_q and self.retune_closed_root:
            raise ValueError("root_relative_q requires retune_closed_root=False.")
        if not isinstance(self.pareto, bool):
            raise ValueError("pareto must be a boolean.")
        if self.pareto and not self.root_relative_q:
            raise ValueError("pareto requires root_relative_q=True.")
        for name, value in (
            ("max_outer_diameter_m", self.max_outer_diameter_m),
            ("minimum_wall_m", self.minimum_wall_m),
            ("q_reward_scale", self.q_reward_scale),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.minimum_wall_m >= self.max_outer_diameter_m / 2:
            raise ValueError("minimum_wall_m must be smaller than the outer radius.")
        if not np.isfinite(self.q_reward_weight) or self.q_reward_weight < 0:
            raise ValueError("q_reward_weight must be finite and nonnegative.")
        if self.q_reward_weight and not self.root_relative_q:
            raise ValueError("Q rewards require root_relative_q=True.")
        if self.workers is not None and (
            not isinstance(self.workers, int)
            or isinstance(self.workers, bool)
            or self.workers < 1
        ):
            raise ValueError("workers must be a positive integer or None.")
        if self.winner_directory is not None and (
            not isinstance(self.winner_directory, (str, Path))
            or not str(self.winner_directory).strip()
        ):
            raise ValueError("winner_directory must be a directory path or None.")
        if self.logbook_directory is not None and (
            not isinstance(self.logbook_directory, (str, Path))
            or not str(self.logbook_directory).strip()
        ):
            raise ValueError("logbook_directory must be a directory path or None.")


@dataclass
class GeometryDNA:
    """Physical geometry values in a legacy-compatible 20/21 or 31/32-value layout."""

    pipe_length_m: float
    hole_positions_m: np.ndarray
    bore_radii_at_holes_m: np.ndarray
    hole_diameters_m: np.ndarray
    bevel_deg: float
    endhole_radius_m: float | None = None
    chimney_heights_m: np.ndarray | None = None
    hole_bevels_deg: np.ndarray | None = None

    def to_vector(self) -> np.ndarray:
        if (self.chimney_heights_m is None) != (self.hole_bevels_deg is None):
            raise ValueError("Independent chimney heights and bevels must be supplied together.")
        if self.chimney_heights_m is not None:
            if self.hole_bevels_deg is None:
                raise ValueError("Independent hole bevels are required with chimney heights.")
            if self.chimney_heights_m.shape != (6,) or self.hole_bevels_deg.shape != (6,):
                raise ValueError("Independent hole arrays must each contain six values.")
            hole_genes = np.r_[self.chimney_heights_m, self.hole_bevels_deg]
        else:
            hole_genes = np.asarray([self.bevel_deg])
        return np.concatenate(
            (
                np.asarray([self.pipe_length_m]),
                np.asarray(self.hole_positions_m, dtype=float),
                np.asarray(self.bore_radii_at_holes_m, dtype=float),
                np.asarray(self.hole_diameters_m, dtype=float),
                hole_genes,
                np.asarray([] if self.endhole_radius_m is None else [self.endhole_radius_m]),
            )
        )

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "GeometryDNA":
        vector = np.asarray(vector, dtype=float)
        if vector.shape not in ((20,), (21,), (31,), (32,)):
            raise ValueError(
                "A geometry genome must contain 20 genes, or 21 with the endhole, "
                "or 31/32 genes with independent holes."
            )
        independent = len(vector) in (31, 32)
        end_index = 31 if independent else 20
        return cls(
            pipe_length_m=float(vector[0]),
            hole_positions_m=vector[1:7].copy(),
            bore_radii_at_holes_m=vector[7:13].copy(),
            hole_diameters_m=vector[13:19].copy(),
            bevel_deg=float(np.mean(vector[25:31])) if independent else float(vector[19]),
            endhole_radius_m=float(vector[end_index]) if len(vector) == end_index + 1 else None,
            chimney_heights_m=vector[19:25].copy() if independent else None,
            hole_bevels_deg=vector[25:31].copy() if independent else None,
        )

    @property
    def dimensional_values(self) -> np.ndarray:
        values = np.r_[
            self.pipe_length_m, self.hole_positions_m,
            self.bore_radii_at_holes_m, self.hole_diameters_m,
        ]
        if self.chimney_heights_m is not None:
            values = np.r_[values, self.chimney_heights_m]
        if self.endhole_radius_m is not None:
            values = np.r_[values, self.endhole_radius_m]
        return values


@dataclass
class GeneticRepairDiagnostics:
    """Variation statistics for normalized offspring proposals in one generation."""

    generation: int
    proposal_count: int
    duplicate_count: int
    gene_names: tuple[str, ...]
    units: tuple[str, ...]
    before_std: np.ndarray
    after_std: np.ndarray
    changed_fraction: np.ndarray


@dataclass
class ParetoCandidate:
    """One nondominated design with per-note objectives and acoustic diagnostics."""

    dna: GeometryDNA
    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    objectives: dict[str, float]
    cost: float
    fitness: float
    pitch_cost: float | None
    q_reward: float
    geometry_penalty: float
    cent_errors: dict[str, float]
    relative_cent_errors: dict[str, float]
    q_factors: dict[str, float | None]


@dataclass
class GeneticOptimizationResult:
    """Best candidate and diagnostics from a genetic geometry search."""

    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    dna: GeometryDNA
    cent_errors: dict[str, float]
    initial_cost: float
    final_cost: float
    initial_fitness: float
    final_fitness: float
    generations: int
    evaluations: int
    root_tuning_satisfied: bool | None
    initial_cent_errors: dict[str, float] = field(default_factory=dict)
    relative_cent_errors: dict[str, float] = field(default_factory=dict)
    initial_relative_cent_errors: dict[str, float] = field(default_factory=dict)
    q_factors: dict[str, float | None] = field(default_factory=dict)
    initial_q_factors: dict[str, float | None] = field(default_factory=dict)
    initial_pitch_cost: float | None = None
    final_pitch_cost: float | None = None
    initial_q_reward: float = 0.0
    final_q_reward: float = 0.0
    initial_geometry_penalty: float = 0.0
    final_geometry_penalty: float = 0.0
    repair_diagnostics: list[GeneticRepairDiagnostics] = field(default_factory=list)
    logbook_path: Path | None = None
    local_refinement_start_cost: float | None = None
    local_refinement_passes_completed: int = 0
    local_refinement_evaluations: int = 0
    pareto_front: list[ParetoCandidate] = field(default_factory=list)

    @property
    def improved(self) -> bool:
        return self.initial_cost - self.final_cost > 1e-6

    def select_pareto(self, index: int) -> "GeneticOptimizationResult":
        """Return a result selecting one retained design without changing the front."""
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.pareto_front):
            raise ValueError("Pareto candidate index is out of range.")
        candidate = self.pareto_front[index]
        root = candidate.cent_errors.get("Degree_1")
        return replace(
            self, bore=candidate.bore, layout=candidate.layout, dna=candidate.dna,
            cent_errors=candidate.cent_errors, relative_cent_errors=candidate.relative_cent_errors,
            q_factors=candidate.q_factors, final_cost=candidate.cost,
            final_fitness=candidate.fitness, final_pitch_cost=candidate.pitch_cost,
            final_q_reward=candidate.q_reward,
            final_geometry_penalty=candidate.geometry_penalty,
            root_tuning_satisfied=None if root is None else abs(root) <= ROOT_TUNING_TOLERANCE_CENTS,
        )


@dataclass
class _CandidateScore:
    vector: np.ndarray
    errors: dict[str, float]
    cost: float
    fitness: float
    root_violation: float
    relative_errors: dict[str, float] = field(default_factory=dict)
    q_factors: dict[str, float | None] = field(default_factory=dict)
    pitch_cost: float | None = None
    q_reward: float = 0.0
    geometry_penalty: float = 0.0

    @property
    def rank(self) -> tuple[float, float]:
        return self.fitness, self.cost


def _note_objective_names(notes: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        note.removeprefix("Octave_") if note in SECOND_REGISTER_FINGERINGS else note
        for note in notes
    ))


def _note_objectives(
    score: _CandidateScore, notes: Sequence[str], weight: float, scale: float,
) -> dict[str, float]:
    """Combine the available registers for each note; lower is better."""
    groups: dict[str, list[tuple[str, float]]] = {
        name: [] for name in _note_objective_names(notes)
    }
    for note in notes:
        upper = note in SECOND_REGISTER_FINGERINGS
        name = note.removeprefix("Octave_") if upper else note
        groups[name].append((note, 0.4 if upper else 0.6))
    objectives = {}
    for name, entries in groups.items():
        total = sum(register_weight for _, register_weight in entries)
        value = 0.0
        for note, register_weight in entries:
            error = score.relative_errors[note]
            q = score.q_factors[note]
            if not np.isfinite(error) or (q is not None and (not np.isfinite(q) or q <= 0)):
                raise ValueError("Pareto objectives require finite pitch errors and positive Q.")
            reward = 0.0 if q is None else weight * q / (q + scale)
            value += register_weight / total * (error ** 2 - reward)
        value += score.geometry_penalty
        if not np.isfinite(value):
            raise ValueError("Pareto objective must be finite.")
        objectives[name] = float(value)
    return objectives


_worker_optimizer: GeneticGeometryOptimizer | None = None


def _initialize_worker(
    key_config: WhistleKeyConfig,
    tuning: TuningProfile,
    bore: TaperedBoreGeometry,
    layout: ToneholeLayout,
    temperature: float,
    mouthpiece: MouthpieceGeometry | None,
    config: GeneticAlgorithmConfig,
) -> None:
    global _worker_optimizer
    _worker_optimizer = GeneticGeometryOptimizer(
        key_config, tuning, bore, layout, temperature, mouthpiece, config
    )


def _score_in_worker(
    task: tuple[np.ndarray, tuple[str, ...]],
) -> _CandidateScore:
    if _worker_optimizer is None:
        raise RuntimeError("Genetic optimization worker is not initialized.")
    vector, notes = task
    return _worker_optimizer._score(
        vector, notes, retune=_worker_optimizer.config.retune_closed_root
    )


class _GeometryGenomeCodec:
    """Map normalized geometry coordinates to physical geometry."""

    def __init__(
        self,
        bore: TaperedBoreGeometry,
        layout: ToneholeLayout,
        config: GeneticAlgorithmConfig,
    ) -> None:
        self.seed_bore = bore
        self.seed_layout = layout
        self.config = config
        self._validate_seed_geometry()
        self.seed_layout.validate(self.seed_bore.length_m)
        self._physical_seed = self._seed_physical_vector()
        self.scales = self._gene_scales()

    def _validate_seed_geometry(self) -> None:
        points = np.asarray(self.seed_bore.segments, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or not np.all(np.isfinite(points))
            or points[0, 0] != 0.0
            or np.any(np.diff(points[:, 0]) <= 0.0)
            or np.any(points[:, 1] <= 0.0)
        ):
            raise ValueError(
                "The seed bore must have finite, increasing segments starting at position 0 "
                "with positive radii."
            )
        if len(self.seed_layout.holes) != len(ACTIVE_HOLE_LABELS):
            raise ValueError("A six-hole seed layout is required.")
        if tuple(hole.label for hole in self.seed_layout.holes) != ACTIVE_HOLE_LABELS:
            raise ValueError("Seed holes must be labeled and ordered from L1 to R3.")
        if not np.isfinite(self.seed_bore.length_m) or self.seed_bore.length_m <= 0:
            raise ValueError("The seed bore length must be finite and positive.")

    def _resized_seed(self, length_m: float) -> TaperedBoreGeometry:
        return self.seed_bore.with_length(length_m)

    def _seed_radii_at(
        self, positions_m: np.ndarray, length_m: float
    ) -> np.ndarray:
        resized = self._resized_seed(length_m)
        points = np.asarray(resized.segments, dtype=float)
        return np.interp(positions_m, points[:, 0], points[:, 1])

    def _seed_physical_vector(self) -> np.ndarray:
        positions = self.seed_layout.positions_m
        radii = self._seed_radii_at(positions, self.seed_bore.length_m)
        return GeometryDNA(
            self.seed_bore.length_m,
            positions,
            radii,
            self.seed_layout.diameters_m,
            self._seed_bevel(),
            self.seed_bore.segments[-1][1] if self.config.optimize_endhole else None,
            chimney_heights_m=np.asarray([
                hole.chimney_height_m for hole in self.seed_layout.holes
            ]) if self.config.independent_hole_geometry else None,
            hole_bevels_deg=np.asarray([
                hole.bevel_deg for hole in self.seed_layout.holes
            ]) if self.config.independent_hole_geometry else None,
        ).to_vector()

    def _gene_scales(self) -> np.ndarray:
        values = self._physical_seed
        scales = np.empty_like(values)
        scales[0] = max(abs(values[0]) * 0.05, 0.001)
        scales[1:7] = max(abs(values[0]) * 0.015, 0.001)
        scales[7:13] = np.maximum(np.abs(values[7:13]) * max(
            self.config.bore_radius_variation_fraction, 0.1
        ), 1e-4)
        scales[13:19] = 0.0015
        if self.config.independent_hole_geometry:
            scales[19:25] = 0.001
            scales[25:31] = 10.0
            if len(values) == 32:
                scales[31] = max(abs(values[31]) * 0.3, 1e-4)
        else:
            scales[19] = 10.0
            if len(values) == 21:
                scales[20] = max(abs(values[20]) * 0.3, 1e-4)
        return scales

    def physical_vector(self, genome: np.ndarray) -> np.ndarray:
        genome = self.repair(genome)
        physical = self._physical_seed + genome * self.scales
        physical[7:13] = MAX_BORE_RADIUS_M - genome[7:13] * (
            MAX_BORE_RADIUS_M - MIN_BORE_RADIUS_M
        )
        if self.config.optimize_endhole:
            physical[-1] = MAX_ENDHOLE_RADIUS_M - genome[-1] * (
                MAX_ENDHOLE_RADIUS_M - MIN_ENDHOLE_RADIUS_M
            )
        if not np.all(np.isfinite(physical)):
            raise ValueError("Decoded geometry genes must all be finite.")
        return physical

    def normalized_vector(self, physical: np.ndarray) -> np.ndarray:
        physical = np.asarray(physical, dtype=float)
        if physical.shape != self._physical_seed.shape or not np.all(np.isfinite(physical)):
            raise ValueError("Physical geometry genes must be finite and match the configured schema.")
        genome = (physical - self._physical_seed) / self.scales
        genome[7:13] = (MAX_BORE_RADIUS_M - physical[7:13]) / (
            MAX_BORE_RADIUS_M - MIN_BORE_RADIUS_M
        )
        if self.config.optimize_endhole:
            genome[-1] = (MAX_ENDHOLE_RADIUS_M - physical[-1]) / (
                MAX_ENDHOLE_RADIUS_M - MIN_ENDHOLE_RADIUS_M
            )
        return self.repair(genome)

    def physical_dna(self, genome: np.ndarray) -> GeometryDNA:
        return GeometryDNA.from_vector(self.physical_vector(genome))

    def repair(self, vector: np.ndarray) -> np.ndarray:
        """Validate genome structure and bounded radius genes without changing them."""
        vector = np.asarray(vector, dtype=float)
        if vector.shape != self._physical_seed.shape or not np.all(np.isfinite(vector)):
            raise ValueError("Genome genes must be finite and match the configured schema.")
        radius_genes = vector[self.radius_indices()]
        if np.any((radius_genes < 0.0) | (radius_genes > 1.0)):
            raise ValueError("Bore and optimized endhole genes must be within [0, 1].")
        return vector.copy()

    def radius_indices(self) -> np.ndarray:
        indices = list(range(7, 13))
        if self.config.optimize_endhole:
            indices.append(len(self._physical_seed) - 1)
        return np.asarray(indices, dtype=int)

    def radius_search_scales(self) -> np.ndarray:
        scales = self.scales[self.radius_indices()].copy()
        scales[:6] /= MAX_BORE_RADIUS_M - MIN_BORE_RADIUS_M
        if self.config.optimize_endhole:
            scales[-1] /= MAX_ENDHOLE_RADIUS_M - MIN_ENDHOLE_RADIUS_M
        return scales

    def _seed_bevel(self) -> float:
        return float(np.mean([hole.bevel_deg for hole in self.seed_layout.holes]))

    def from_geometry(self) -> np.ndarray:
        physical = self._physical_seed.copy()
        physical[7:13] = np.clip(physical[7:13], MIN_BORE_RADIUS_M, MAX_BORE_RADIUS_M)
        if self.config.optimize_endhole:
            physical[-1] = np.clip(physical[-1], MIN_ENDHOLE_RADIUS_M, MAX_ENDHOLE_RADIUS_M)
        return self.normalized_vector(physical)

    def _bore_radius_penalty(self, dna: GeometryDNA) -> float:
        """Return the cost of downstream radius increases."""
        radii = np.r_[self.seed_bore.segments[0][1], dna.bore_radii_at_holes_m]
        end_radius = (
            dna.endhole_radius_m
            if dna.endhole_radius_m is not None
            else self.seed_bore.segments[-1][1]
        )
        widening = np.maximum(np.diff(np.r_[radii, end_radius]), 0.0)
        return float(5.0 * np.sum(widening / 0.001))

    def constraint_penalty(self, genome: np.ndarray) -> float:
        """Return the geometry penalty for design-limit violations."""
        dna = self.physical_dna(genome)
        violations: list[tuple[float, float]] = []

        def below(
            value: float | np.ndarray, lower: float | np.ndarray, scale: float
        ) -> None:
            violations.append(
                (float(np.maximum(0.0, lower - np.asarray(value)).max()), scale)
            )

        def above(
            value: float | np.ndarray, upper: float | np.ndarray, scale: float
        ) -> None:
            violations.append(
                (float(np.maximum(0.0, np.asarray(value) - upper).max()), scale)
            )

        length_scale = max(self.seed_bore.length_m * 0.05, 1e-4)
        below(dna.pipe_length_m, 0.95 * self.seed_bore.length_m, length_scale)
        above(dna.pipe_length_m, 1.05 * self.seed_bore.length_m, length_scale)
        positions = dna.hole_positions_m
        gaps = np.asarray(MIN_ADJACENT_HOLE_SPACINGS_M, dtype=float)
        below(positions, 0.0, 0.018)
        below(positions[0], 0.018, 0.018)
        below(np.diff(positions), gaps, 0.018)
        below(dna.pipe_length_m - positions[-1], MIN_BOTTOM_END_DISTANCE_M, 0.03)
        below(dna.bore_radii_at_holes_m, 0.0, 0.001)
        below(
            dna.bore_radii_at_holes_m - dna.hole_diameters_m / 2,
            0.0,
            0.001,
        )
        below(dna.hole_diameters_m, MIN_HOLE_DIAMETER_M, 0.0015)
        above(dna.hole_diameters_m, MAX_HOLE_DIAMETER_M, 0.0015)

        if self.config.independent_hole_geometry:
            below(dna.bore_radii_at_holes_m, MIN_HOLE_DIAMETER_M / 2, 0.001)
            above(
                dna.bore_radii_at_holes_m,
                self.config.max_outer_diameter_m / 2 - self.config.minimum_wall_m,
                0.001,
            )
            below(dna.chimney_heights_m, self.config.minimum_wall_m, 0.001)
            above(
                dna.chimney_heights_m,
                self.config.max_outer_diameter_m / 2 - dna.bore_radii_at_holes_m,
                0.001,
            )
            bevels = (
                dna.hole_bevels_deg if self.config.optimize_bevel
                else np.asarray([hole.bevel_deg for hole in self.seed_layout.holes])
            )
            if self.config.optimize_bevel:
                below(bevels, 0.0, MAX_BEVEL_DEG)
                above(bevels, MAX_BEVEL_DEG, MAX_BEVEL_DEG)
            for index, (hole, angle) in enumerate(zip(self.seed_layout.holes, bevels)):
                side = "bore" if self.config.optimize_bevel else hole.bevel_side
                if side == "bore" and 0.0 <= angle <= MAX_BEVEL_DEG:
                    inner = (
                        dna.hole_diameters_m[index] / 2
                        + dna.chimney_heights_m[index] * np.tan(np.radians(angle))
                    )
                    violations.append(
                        (max(0.0, inner - dna.bore_radii_at_holes_m[index]), 0.001)
                    )
        elif self.config.optimize_bevel:
            below(dna.bevel_deg, 0.0, MAX_BEVEL_DEG)
            above(dna.bevel_deg, MAX_BEVEL_DEG, MAX_BEVEL_DEG)
        terminal_length = (
            self.seed_bore.length_m - self.seed_bore.segments[-2][0]
            if len(self.seed_bore.segments) > 2 else 0.020
        )
        terminal_start = dna.pipe_length_m - terminal_length
        below(terminal_start - positions[-1], 1e-4, 0.03)
        penalty = sum((amount / scale) ** 2 for amount, scale in violations)
        return float(1e6 * penalty + self._bore_radius_penalty(dna))

    def is_simulatable(self, genome: np.ndarray) -> bool:
        dna = self.physical_dna(genome)
        terminal_length = (
            self.seed_bore.length_m - self.seed_bore.segments[-2][0]
            if len(self.seed_bore.segments) > 2 else 0.020
        )
        values = dna.to_vector()
        if (
            dna.pipe_length_m <= terminal_length
            or np.any(dna.hole_positions_m < 0)
            or np.any(dna.hole_positions_m >= dna.pipe_length_m)
            or np.any(np.diff(dna.hole_positions_m) <= 0)
            or dna.hole_positions_m[-1] >= dna.pipe_length_m - terminal_length
            or np.any(dna.bore_radii_at_holes_m <= 0)
            or np.any(dna.hole_diameters_m <= 0)
            or (dna.chimney_heights_m is not None and np.any(dna.chimney_heights_m <= 0))
            or (dna.endhole_radius_m is not None and dna.endhole_radius_m <= 0)
            or not np.all(np.isfinite(values))
        ):
            return False
        if self.config.optimize_bevel:
            bevels = (
                dna.hole_bevels_deg if dna.hole_bevels_deg is not None
                else np.asarray([dna.bevel_deg])
            )
        else:
            bevels = np.asarray([hole.bevel_deg for hole in self.seed_layout.holes])
        return bool(np.all((bevels >= 0) & (bevels <= MAX_BEVEL_DEG)))

    def decode(self, vector: np.ndarray) -> tuple[TaperedBoreGeometry, ToneholeLayout]:
        dna = self.physical_dna(vector)
        seed_profile = self._resized_seed(dna.pipe_length_m)
        seed_points = np.asarray(seed_profile.segments, dtype=float)
        knot_positions = np.unique(
            np.concatenate((seed_points[:, 0], dna.hole_positions_m))
        )
        end_radius = (
            dna.endhole_radius_m
            if dna.endhole_radius_m is not None
            else seed_points[-1, 1]
        )
        profile_positions = np.r_[0.0, dna.hole_positions_m, dna.pipe_length_m]
        profile_radii = np.r_[seed_points[0, 1], dna.bore_radii_at_holes_m, end_radius]
        if len(seed_points) > 2 or dna.endhole_radius_m is not None:
            terminal_taper_start = (
                seed_points[-2, 0] if len(seed_points) > 2 else dna.pipe_length_m - 0.020
            )
            knot_positions = np.union1d(knot_positions, [terminal_taper_start])
            profile_positions = np.r_[
                0.0,
                dna.hole_positions_m,
                terminal_taper_start,
                dna.pipe_length_m,
            ]
            profile_radii = np.r_[
                seed_points[0, 1], dna.bore_radii_at_holes_m,
                dna.bore_radii_at_holes_m[-1], end_radius,
            ]
        knot_radii = np.interp(knot_positions, profile_positions, profile_radii)
        bore = TaperedBoreGeometry(
            name=self.seed_bore.name,
            segments=[
                (float(position), float(radius))
                for position, radius in zip(knot_positions, knot_radii)
            ],
        )
        holes = ToneholeLayout(
            [
                UndercutTonehole(
                    label=hole.label,
                    position_m=float(dna.hole_positions_m[index]),
                    diameter_m=float(dna.hole_diameters_m[index]),
                    chimney_height_m=(
                        float(dna.chimney_heights_m[index])
                        if dna.chimney_heights_m is not None else hole.chimney_height_m
                    ),
                    bevel_deg=(
                        float(dna.hole_bevels_deg[index]) if dna.hole_bevels_deg is not None
                        else dna.bevel_deg if self.config.optimize_bevel else hole.bevel_deg
                    ),
                    bevel_side=(
                        "bore" if self.config.independent_hole_geometry and self.config.optimize_bevel
                        else hole.bevel_side
                    ),
                )
                for index, hole in enumerate(self.seed_layout.holes)
            ]
        )
        return bore, holes


class GeneticGeometryOptimizer:
    """Search bore and tonehole designs with continuous genes and geometry penalties."""

    def __init__(
        self,
        key_config: WhistleKeyConfig,
        tuning: TuningProfile,
        bore: TaperedBoreGeometry,
        layout: ToneholeLayout,
        temperature: float = DEFAULT_TEMPERATURE,
        mouthpiece: MouthpieceGeometry | None = None,
        config: GeneticAlgorithmConfig | None = None,
    ) -> None:
        self.key_config = key_config
        self.tuning = tuning
        self.temperature = temperature
        self.mouthpiece = mouthpiece
        self.config = config or GeneticAlgorithmConfig()
        self.codec = _GeometryGenomeCodec(bore, layout, self.config)
        self._evaluations = 0
        self._cache: dict[tuple[float, ...], _CandidateScore] = {}
        self._repair_samples: list[tuple[np.ndarray, np.ndarray]] | None = None

    def _cent_errors(
        self, vector: np.ndarray, notes: Sequence[str]
    ) -> dict[str, float]:
        bore, layout = self.codec.decode(vector)
        acoustic_bore: TaperedBoreGeometry | WhistleInstrument = bore
        if self.mouthpiece is not None:
            acoustic_bore = WhistleGeometryFactory(
                temperature=self.temperature
            ).create_tapered_instrument(self.mouthpiece, bore)
        model = OpenWInDToneholeModel(
            acoustic_bore,
            layout,
            self.temperature,
            hole_position_offset_m=self.mouthpiece.l_mouth if self.mouthpiece else 0.0,
        )
        base_targets = generate_key_frequencies(self.key_config, "12-TET")
        errors: dict[str, float] = {}
        for note in notes:
            fingering = SECOND_REGISTER_FINGERINGS.get(note, note)
            if note in SECOND_REGISTER_FINGERINGS and note != "Octave_Degree_1":
                target = 2.0 * self.tuning.get_target_frequency(fingering, base_targets[fingering])
            else:
                target = self.tuning.get_target_frequency(note, base_targets[note])
            upper = note in SECOND_REGISTER_FINGERINGS and self.config.include_second_register
            response = model.response(
                fingering,
                target,
                f_min=(0.8 if upper else 0.75) * target,
                f_max=(1.2 if upper else 1.25) * target,
                n_points=300,
            )
            if upper and not len(find_peaks(response.admittance)[0]):
                errors[note] = MISSING_UPPER_RESONANCE_COST_CENTS
                continue
            errors[note] = float(
                1200.0 * np.log2(response.peak_frequency_hz / target)
            )
        return errors

    def _relative_q_score(
        self, vector: np.ndarray, notes: Sequence[str]
    ) -> _CandidateScore:
        penalty = self.codec.constraint_penalty(vector)
        bore, layout = self.codec.decode(vector)
        acoustic_bore: TaperedBoreGeometry | WhistleInstrument = bore
        if self.mouthpiece is not None:
            acoustic_bore = WhistleGeometryFactory(
                temperature=self.temperature
            ).create_tapered_instrument(self.mouthpiece, bore)
        model = OpenWInDToneholeModel(
            acoustic_bore,
            layout,
            self.temperature,
            hole_position_offset_m=self.mouthpiece.l_mouth if self.mouthpiece else 0.0,
        )
        base_targets = generate_key_frequencies(self.key_config, "12-TET")
        requested = list(dict.fromkeys(notes))
        for note in notes:
            root = "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
            if root not in requested:
                requested.append(root)

        errors: dict[str, float] = {}
        q_factors: dict[str, float | None] = {}
        missing: set[str] = set()
        for note in requested:
            fingering = SECOND_REGISTER_FINGERINGS.get(note, note)
            if note in SECOND_REGISTER_FINGERINGS and note != "Octave_Degree_1":
                target = 2.0 * self.tuning.get_target_frequency(
                    fingering, base_targets[fingering]
                )
            else:
                target = self.tuning.get_target_frequency(note, base_targets[note])
            upper = note in SECOND_REGISTER_FINGERINGS
            response = model.response(
                fingering,
                target,
                f_min=(0.8 if upper else 0.75) * target,
                f_max=(1.2 if upper else 1.25) * target,
                n_points=1201,
            )
            if not len(find_peaks(response.admittance)[0]):
                errors[note] = MISSING_UPPER_RESONANCE_COST_CENTS
                q_factors[note] = None
                missing.add(note)
                continue
            errors[note] = float(
                1200.0 * np.log2(response.peak_frequency_hz / target)
            )
            rows = resonance_peak_rows(response.frequencies_hz, response.impedance, "Y")
            peak = min(rows, key=lambda row: abs(float(row["Peak (Hz)"]) - target))
            q = peak["Q"]
            q_factors[note] = float(q) if q is not None else None

        relative_errors: dict[str, float] = {}
        for note in notes:
            root = "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
            if note == root:
                error = errors[note]
            elif note in missing or root in missing:
                error = MISSING_UPPER_RESONANCE_COST_CENTS
            else:
                error = errors[note] - errors[root]
            relative_errors[note] = error
        pitch_cost = float(sum(normalized_pitch_costs(relative_errors).values()))
        q_reward = float(sum(normalized_q_rewards(
            {note: q_factors[note] for note in notes},
            weight=self.config.q_reward_weight, scale=self.config.q_reward_scale,
        ).values()))
        cost = pitch_cost - q_reward + penalty
        if not np.isfinite(cost):
            raise ValueError("Non-finite tuning cost during genetic optimization.")
        return _CandidateScore(
            vector, {note: errors[note] for note in notes}, cost, cost, 0.0,
            relative_errors, {note: q_factors[note] for note in notes},
            pitch_cost, q_reward, penalty,
        )

    def _retune_length(self, vector: np.ndarray) -> tuple[np.ndarray, float]:
        dna = self.codec.physical_dna(vector)
        length = dna.pipe_length_m
        trials: dict[float, tuple[np.ndarray, float]] = {}

        def root_error(trial_length: float) -> float:
            if trial_length not in trials:
                trial = vector.copy()
                trial[0] = (trial_length - self.codec._physical_seed[0]) / self.codec.scales[0]
                error = (
                    self._cent_errors(trial, ("Degree_1",))["Degree_1"]
                    if self.codec.is_simulatable(trial)
                    else float(np.sign(trial_length - length) * MISSING_UPPER_RESONANCE_COST_CENTS)
                )
                if not np.isfinite(error):
                    raise ValueError("Non-finite closed-root error during length retuning.")
                trials[trial_length] = (trial, error)
            return trials[trial_length][1]

        start_error = root_error(length)
        if abs(start_error) <= 1e-3:
            return trials[length]

        step = max(0.05 * length, 0.005)
        for _ in range(24):
            endpoint = length + (step if start_error > 0 else -step)
            if endpoint <= 0:
                step *= 0.5
                continue
            error = root_error(endpoint)
            if abs(error) <= 1e-3:
                return trials[endpoint]
            if np.signbit(start_error) != np.signbit(error):
                left, right = sorted((length, endpoint))
                tuned_length = brentq(root_error, left, right, xtol=1e-8)
                if abs(root_error(tuned_length)) <= ROOT_TUNING_TOLERANCE_CENTS:
                    return trials[tuned_length]
            step *= 2.0
        # If the target cannot be bracketed, keep the closest observed trial.
        return min(trials.values(), key=lambda trial: abs(trial[1]))

    def _score(
        self, vector: np.ndarray, notes: Sequence[str], *, retune: bool
    ) -> _CandidateScore:
        penalty = self.codec.constraint_penalty(vector)
        if not self.codec.is_simulatable(vector):
            invalid_cost = 1e12 + penalty
            errors = {note: MISSING_UPPER_RESONANCE_COST_CENTS for note in notes}
            return _CandidateScore(
                vector.copy(), errors, invalid_cost, invalid_cost, 0.0,
                errors.copy(), dict.fromkeys(notes), invalid_cost, 0.0, penalty,
            )
        if self.config.root_relative_q:
            return self._relative_q_score(vector, notes)
        root_selected = "Degree_1" in notes
        if retune and root_selected:
            vector, root_error = self._retune_length(vector)
            penalty = self.codec.constraint_penalty(vector)
            if not self.codec.is_simulatable(vector):
                invalid_cost = 1e12 + penalty
                invalid_errors = {
                    note: MISSING_UPPER_RESONANCE_COST_CENTS for note in notes
                }
                return _CandidateScore(
                    vector, invalid_errors, invalid_cost, invalid_cost, 0.0,
                    invalid_errors.copy(), dict.fromkeys(notes), invalid_cost, 0.0, penalty,
                )
            other_notes = tuple(note for note in notes if note != "Degree_1")
            errors = self._cent_errors(vector, other_notes) if other_notes else {}
            errors["Degree_1"] = root_error
            errors = {note: errors[note] for note in notes}
        else:
            errors = self._cent_errors(vector, notes)
        pitch_cost = float(sum(error * error for error in errors.values()))
        cost = pitch_cost + penalty
        if not np.isfinite(cost):
            raise ValueError("Non-finite tuning cost during genetic optimization.")
        violation = (
            max(0.0, abs(errors["Degree_1"]) - ROOT_TUNING_TOLERANCE_CENTS)
            if root_selected else 0.0
        )
        if self.config.retune_closed_root:
            fitness = cost + 1e6 * violation ** 2
            return _CandidateScore(
                vector, errors, cost, fitness, violation,
                pitch_cost=pitch_cost, geometry_penalty=penalty,
            )
        fitness = cost + 1e6 * violation ** 2
        return _CandidateScore(
            vector, errors, cost, fitness, 0.0,
            pitch_cost=pitch_cost, geometry_penalty=penalty,
        )

    def _evaluate(self, vector: np.ndarray, notes: Sequence[str]) -> _CandidateScore:
        candidate = self.codec.repair(vector)
        key = tuple(float(value) for value in candidate)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._score(
            candidate, notes, retune=self.config.retune_closed_root
        )
        self._cache[key] = result
        self._evaluations += 1
        return result

    def _evaluate_population(
        self,
        population: Sequence[np.ndarray],
        notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None,
    ) -> list[_CandidateScore]:
        if executor is None:
            return [self._evaluate(candidate, notes) for candidate in population]
        keys = []
        uncached: dict[tuple[float, ...], np.ndarray] = {}
        for candidate in population:
            candidate = self.codec.repair(candidate)
            key = self._individual_key(candidate)
            keys.append(key)
            if key not in self._cache:
                uncached[key] = candidate
        results = list(executor.map(
            _score_in_worker, ((candidate, notes) for candidate in uncached.values())
        ))
        for key, result in zip(uncached, results):
            self._cache[key] = result
            self._evaluations += 1
        return [self._cache[key] for key in keys]

    def _worker_count(self) -> int:
        if self.config.workers is None:
            available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
            workers = max(1, available - 1)
        else:
            workers = self.config.workers
        limit = 61 if sys.platform == "win32" else self.config.population_size
        return min(workers, self.config.population_size, limit)

    def _mutation_scales(self, vector: np.ndarray) -> np.ndarray:
        scales = np.full(len(vector), self.config.mutation_scale)
        scales[self.codec.radius_indices()] *= self.codec.radius_search_scales()
        if self.config.bore_radius_variation_fraction == 0:
            scales[7:13] = 0.0
            if self.config.optimize_endhole:
                scales[-1] = 0.0
        if not self.config.optimize_bevel:
            bevel = slice(25, 31) if self.config.independent_hole_geometry else slice(19, 20)
            scales[bevel] = 0.0
        return scales

    def _initial_population(
        self,
        seed: np.ndarray,
        rng: np.random.Generator,
        winners: Sequence[np.ndarray] = (),
    ) -> np.ndarray:
        population = [seed.copy()]
        seen = {self._individual_key(seed)}
        for winner in winners:
            candidate = self.codec.repair(winner)
            key = self._individual_key(candidate)
            if key not in seen and len(population) < self.config.population_size:
                population.append(candidate)
                seen.add(key)
        while len(population) < self.config.population_size:
            population.append(self._new_random_individual(seed, rng, seen))
        return np.asarray(population)

    def _archive_context(self, notes: tuple[str, ...]) -> dict[str, Any]:
        context: dict[str, Any] = {
            "scoring_revision": 8,
            "genome_schema": 4 if self.config.independent_hole_geometry else 3,
            "genome_representation": "bounded_radius_seed_centered_normalized",
            "key": asdict(self.key_config),
            "tuning": asdict(self.tuning),
            "bore": asdict(self.codec.seed_bore),
            "holes": [asdict(hole) for hole in self.codec.seed_layout.holes],
            "temperature": self.temperature,
            "mouthpiece": asdict(self.mouthpiece) if self.mouthpiece is not None else None,
            "notes": notes,
            "geometry_and_scoring": {
                "bore_radius_variation_fraction": self.config.bore_radius_variation_fraction,
                "geometry_penalty_weight": 1e6,
                "bore_widening_penalty_per_mm": 5.0,
                "bore_radius_range_m": [MIN_BORE_RADIUS_M, MAX_BORE_RADIUS_M],
                "endhole_radius_range_m": [MIN_ENDHOLE_RADIUS_M, MAX_ENDHOLE_RADIUS_M],
                "optimize_endhole": self.config.optimize_endhole,
                "optimize_bevel": self.config.optimize_bevel,
                "max_bevel_deg": MAX_BEVEL_DEG,
                "retune_closed_root": self.config.retune_closed_root,
                "include_second_register": self.config.include_second_register,
                "root_relative_q": self.config.root_relative_q,
                "independent_hole_geometry": self.config.independent_hole_geometry,
                "max_outer_diameter_m": self.config.max_outer_diameter_m,
                "minimum_wall_m": self.config.minimum_wall_m,
                "q_reward_weight": self.config.q_reward_weight,
                "q_reward_scale": self.config.q_reward_scale,
            },
        }
        if self.config.pareto:
            context["selection_mode"] = "pareto"
            context["objective_names"] = _note_objective_names(notes)
            context["objective_revision"] = 1
        return context
    def _winner_archive(self, notes: tuple[str, ...]) -> WinnerArchive | None:
        if self.config.winner_directory is None:
            return None
        return WinnerArchive(Path(self.config.winner_directory), self._archive_context(notes))

    @staticmethod
    def _individual_key(vector: np.ndarray) -> tuple[float, ...]:
        return tuple(float(value) for value in vector)

    def _new_random_individual(
        self,
        seed: np.ndarray,
        rng: np.random.Generator,
        seen: set[tuple[float, ...]],
    ) -> np.ndarray:
        scales = np.full(len(seed), 0.2)
        scales[self.codec.radius_indices()] *= self.codec.radius_search_scales()
        if self.config.bore_radius_variation_fraction == 0:
            scales[7:13] = 0.0
            if self.config.optimize_endhole:
                scales[-1] = 0.0
        if not self.config.optimize_bevel:
            bevel = slice(25, 31) if self.config.independent_hole_geometry else slice(19, 20)
            scales[bevel] = 0.0
        for _ in range(1000):
            candidate = self._bounded_random_step(seed, scales, rng)
            key = self._individual_key(candidate)
            if key not in seen:
                seen.add(key)
                return candidate
        raise RuntimeError(
            "Unable to generate a unique normalized individual."
        )

    def _bounded_random_step(
        self, vector: np.ndarray, scales: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        self.codec.repair(vector)
        candidate = vector + rng.normal(size=vector.shape) * scales
        for index in self.codec.radius_indices():
            while not 0.0 <= candidate[index] <= 1.0:
                candidate[index] = vector[index] + rng.normal() * scales[index]
        return self.codec.repair(candidate)

    @staticmethod
    def _tournament(
        population: np.ndarray,
        scores: Sequence[_CandidateScore],
        rng: np.random.Generator,
        tournament_size: int = 3,
    ) -> np.ndarray:
        contestants = rng.integers(0, len(population), size=tournament_size)
        winner = min(contestants, key=lambda index: scores[index].rank)
        return population[winner]

    @staticmethod
    def _breeding_costs(
        scores: Sequence[_CandidateScore],
    ) -> list[np.ndarray | None]:
        groups = [
            (f"Degree_{degree}", f"Octave_Degree_{degree}")
            + (("Octave_Degree_1",) if degree == 7 else ())
            for degree in range(7, 1, -1)
        ] + [("Degree_1", "Octave_Degree_1")]
        block_costs: list[list[float]] = [[] for _ in groups]
        for score in scores:
            errors = score.relative_errors or score.errors
            if not errors or not np.all(np.isfinite(list(errors.values()))):
                raise ValueError("Specialist breeding requires consistent finite pitch scores.")
            for costs, notes in zip(block_costs, groups):
                selected = {
                    note: score.errors[note]
                    if note in ("Degree_1", "Octave_Degree_1") else errors[note]
                    for note in notes if note in errors
                }
                if selected:
                    costs.append(sum(normalized_pitch_costs(selected).values()))
        blocks = [np.asarray(costs) if costs else None for costs in block_costs]
        if any(
            costs is not None and (
                len(costs) != len(scores) or not np.all(np.isfinite(costs))
            )
            for costs in blocks
        ):
            raise ValueError("Specialist breeding requires consistent finite pitch scores.")
        return blocks

    def _specialist_child(
        self,
        population: np.ndarray,
        scores: Sequence[_CandidateScore],
        block_costs: Sequence[np.ndarray | None],
        rng: np.random.Generator,
    ) -> np.ndarray:
        child = self._tournament(population, scores, rng).copy()
        if rng.random() < self.config.crossover_rate:
            offsets = [1, 7, 13]
            if self.config.independent_hole_geometry:
                offsets += [19, 25]
            for block, costs in enumerate(block_costs):
                if costs is None:
                    parent = self._tournament(population, scores, rng)
                else:
                    contestants = rng.integers(0, len(population), size=3)
                    winner = min(
                        contestants, key=lambda index: (costs[index], scores[index].rank)
                    )
                    parent = population[winner]
                if block < 6:
                    indices = [offset + block for offset in offsets]
                    child[indices] = parent[indices]
                else:
                    child[0] = parent[0]
                    if self.config.optimize_endhole:
                        child[-1] = parent[-1]
        return self._child(child, child, rng)

    def _child(
        self,
        first: np.ndarray,
        second: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        self.codec.repair(first)
        self.codec.repair(second)
        child = first.copy()
        if rng.random() < self.config.crossover_rate:
            alpha = rng.random(size=first.shape)
            child = first + alpha * (second - first)
            inherit_first = rng.random(size=6) < 0.5
            offsets = [1, 7, 13]
            if self.config.independent_hole_geometry:
                offsets += [19, 25]
            for offset in offsets:
                block = slice(offset, offset + 6)
                child[block] = np.where(inherit_first, first[block], second[block])
        mutation_mask = rng.random(size=child.shape) < self.config.mutation_rate
        scales = self._mutation_scales(child)
        mutated = self._bounded_random_step(child, scales * mutation_mask, rng)
        repaired = self.codec.repair(mutated)
        if self._repair_samples is not None:
            self._repair_samples.append((mutated.copy(), repaired.copy()))
        return repaired

    def _summarize_repair(
        self, generation: int, seed: np.ndarray, duplicate_count: int,
        samples: list[tuple[np.ndarray, np.ndarray]],
    ) -> GeneticRepairDiagnostics:
        names = (
            ["pipe_length"]
            + [f"position_{label}" for label in ACTIVE_HOLE_LABELS]
            + [f"bore_radius_{label}" for label in ACTIVE_HOLE_LABELS]
            + [f"diameter_{label}" for label in ACTIVE_HOLE_LABELS]
        )
        units = ["normalized"] * len(names)
        dna = self.codec.physical_dna(seed)
        if dna.chimney_heights_m is not None:
            names += [f"chimney_{label}" for label in ACTIVE_HOLE_LABELS]
            names += [f"bevel_{label}" for label in ACTIVE_HOLE_LABELS]
            units += ["normalized"] * 12
        else:
            names.append("bevel")
            units.append("normalized")
        if dna.endhole_radius_m is not None:
            names.append("endhole_radius")
            units.append("normalized")
        before = np.asarray([sample[0] for sample in samples])
        after = np.asarray([sample[1] for sample in samples])
        return GeneticRepairDiagnostics(
            generation=generation,
            proposal_count=len(samples),
            duplicate_count=duplicate_count,
            gene_names=tuple(names),
            units=tuple(units),
            before_std=np.std(before, axis=0),
            after_std=np.std(after, axis=0),
            changed_fraction=np.mean(np.abs(before - after) > 1e-12, axis=0),
        )

    def _local_neighbors(self, vector: np.ndarray) -> list[np.ndarray]:
        neighbors: dict[tuple[float, ...], np.ndarray] = {}
        for index in range(len(vector)):
            is_bevel = (
                25 <= index < 31 if self.config.independent_hole_geometry
                else index == 19
            )
            if is_bevel and not self.config.optimize_bevel:
                continue
            if (
                7 <= index < 13
                and self.config.bore_radius_variation_fraction == 0
            ):
                continue
            if (
                self.config.optimize_endhole and index == len(vector) - 1
                and self.config.bore_radius_variation_fraction == 0
            ):
                continue
            step = 0.1 if is_bevel else 0.02
            for direction in (-1, 1):
                proposal = vector.copy()
                proposal[index] += direction * step
                if index in self.codec.radius_indices() and not 0.0 <= proposal[index] <= 1.0:
                    continue
                repaired = self.codec.repair(proposal)
                key = self._individual_key(repaired)
                if key != self._individual_key(vector):
                    neighbors[key] = repaired
        return list(neighbors.values())

    def _refine_local(
        self,
        best: _CandidateScore,
        notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None,
    ) -> tuple[_CandidateScore, int]:
        completed = 0
        for _ in range(self.config.local_refinement_passes):
            neighbors = self._local_neighbors(best.vector)
            completed += 1
            if not neighbors:
                break
            scores = self._evaluate_population(neighbors, notes, executor)
            candidate = min(scores, key=lambda score: score.rank)
            if candidate.rank >= best.rank:
                break
            best = candidate
        return best, completed

    def _objective_matrix(
        self, scores: Sequence[_CandidateScore], notes: tuple[str, ...],
    ) -> np.ndarray:
        return np.asarray([
            list(_note_objectives(
                score, notes, self.config.q_reward_weight, self.config.q_reward_scale
            ).values())
            for score in scores
        ])

    def _pareto_front(
        self, scores: Sequence[_CandidateScore], notes: tuple[str, ...],
    ) -> list[_CandidateScore]:
        unique = {self._individual_key(score.vector): score for score in scores}
        candidates = [
            score for score in unique.values()
            if self.codec.is_simulatable(score.vector)
        ]
        if not candidates:
            return []
        values = self._objective_matrix(candidates, notes)
        chosen = pareto_select(values, 100, front_only=True)
        ranks, _ = pareto_order(values)
        scalar_best = min(
            (index for index in range(len(candidates)) if ranks[index] == 0),
            key=lambda index: candidates[index].rank,
        )
        if scalar_best not in chosen:
            chosen[-1] = scalar_best
        return [candidates[index] for index in chosen]

    def _pareto_candidate(
        self, score: _CandidateScore, notes: tuple[str, ...],
    ) -> ParetoCandidate:
        bore, layout = self.codec.decode(score.vector)
        return ParetoCandidate(
            dna=self.codec.physical_dna(score.vector),
            bore=bore,
            layout=layout,
            objectives=_note_objectives(
                score, notes, self.config.q_reward_weight, self.config.q_reward_scale,
            ),
            cost=score.cost,
            fitness=score.fitness,
            pitch_cost=score.pitch_cost,
            q_reward=score.q_reward,
            geometry_penalty=score.geometry_penalty,
            cent_errors=score.errors,
            relative_cent_errors=score.relative_errors,
            q_factors=score.q_factors,
        )

    def _refine_pareto(
        self,
        start: _CandidateScore,
        front: list[_CandidateScore],
        notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None,
    ) -> tuple[list[_CandidateScore], int]:
        current = start
        visited = {self._individual_key(current.vector)}
        completed = 0
        for _ in range(self.config.local_refinement_passes):
            neighbors = self._local_neighbors(current.vector)
            completed += 1
            if not neighbors:
                break
            scores = self._evaluate_population(neighbors, notes, executor)
            front = self._pareto_front([*front, *scores], notes)
            unvisited = [
                candidate for candidate in front
                if self._individual_key(candidate.vector) not in visited
                and any(
                    self._individual_key(candidate.vector) == self._individual_key(score.vector)
                    for score in scores
                )
            ]
            if not unvisited:
                break
            candidate = min(unvisited, key=lambda score: score.rank)
            if candidate.rank >= current.rank:
                break
            current = candidate
            visited.add(self._individual_key(current.vector))
        return front, completed

    def _evolve_pareto(
        self,
        population: np.ndarray,
        seed: np.ndarray,
        notes: tuple[str, ...],
        rng: np.random.Generator,
        executor: ProcessPoolExecutor | None,
        progress_callback: Callable[[int, float, float, int], None] | None,
        repair_diagnostics: list[GeneticRepairDiagnostics],
        generation_history: list[dict[str, int | float]],
        local_history: list[tuple[float, int, int]],
        baseline: _CandidateScore,
        archived_scores: Sequence[_CandidateScore],
    ) -> list[_CandidateScore]:
        scores = self._evaluate_population(population, notes, executor)
        front = self._pareto_front([baseline, *scores, *archived_scores], notes)
        for generation in range(1, self.config.generations + 1):
            local_passes = local_evaluations = 0
            start = min(front, key=lambda score: score.rank)
            if self.config.local_refinement_passes:
                evaluations_before = self._evaluations
                front, local_passes = self._refine_pareto(start, front, notes, executor)
                local_evaluations = self._evaluations - evaluations_before
                local_history.append((start.cost, local_passes, local_evaluations))
            pool = list({self._individual_key(s.vector): s for s in [*scores, *front]}.values())
            chosen = pareto_select(self._objective_matrix(pool, notes), self.config.population_size)
            scores = [pool[index] for index in chosen]
            population = np.asarray([score.vector for score in scores])
            ranks, crowding = pareto_order(self._objective_matrix(scores, notes))

            def tournament() -> np.ndarray:
                contestants = rng.integers(0, len(scores), size=2)
                winner = min(contestants, key=lambda i: (ranks[i], -crowding[i], int(i)))
                return population[winner]

            offspring = []
            seen: set[tuple[float, ...]] = set()
            samples: list[tuple[np.ndarray, np.ndarray]] = []
            self._repair_samples = samples
            duplicate_count = 0
            while len(offspring) < self.config.population_size:
                child = self._child(tournament(), tournament(), rng)
                key = self._individual_key(child)
                if key in seen:
                    duplicate_count += 1
                    child = self._new_random_individual(seed, rng, seen)
                else:
                    seen.add(key)
                offspring.append(child)
            self._repair_samples = None
            if samples:
                repair_diagnostics.append(
                    self._summarize_repair(generation, seed, duplicate_count, samples)
                )
            children = self._evaluate_population(offspring, notes, executor)
            front = self._pareto_front([*front, *children], notes)
            pool = list({self._individual_key(s.vector): s for s in [*scores, *children]}.values())
            selected = pareto_select(self._objective_matrix(pool, notes), self.config.population_size)
            scores = [pool[index] for index in selected]
            best = min(front, key=lambda score: score.rank)
            generation_history.append({
                "generation": generation,
                "best_cost": best.cost,
                "best_fitness": best.fitness,
                "unique_candidates_scored": self._evaluations,
                "local_refinement_start_cost": start.cost,
                "local_refinement_passes_completed": local_passes,
                "local_refinement_evaluations": local_evaluations,
                "pareto_front_size": len(front),
            })
            if progress_callback is not None:
                progress_callback(generation, best.cost, best.fitness, self._evaluations)
        return front

    def optimize(
        self,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[int, float, float, int], None] | None = None,
    ) -> GeneticOptimizationResult:
        """Run the search and optionally report each generation's best score.

        The callback receives the 1-based generation, best cost, best fitness,
        and number of unique candidates scored so far.
        """
        available_notes = list(DEGREE_LABELS)
        if self.config.include_second_register:
            available_notes.extend(note for note in SECOND_REGISTER_FINGERINGS if note not in DEGREE_LABELS)
        selected_notes = tuple(available_notes if notes is None else notes)
        if not selected_notes:
            raise ValueError("At least one tuning note is required.")
        unknown_notes = set(selected_notes) - set(available_notes)
        if unknown_notes:
            raise ValueError(f"Unknown tuning notes: {sorted(unknown_notes)}.")
        if self.config.pareto and len(set(selected_notes)) != len(selected_notes):
            raise ValueError("Pareto scoring requires distinct notes.")

        started_at = datetime.now(timezone.utc)
        started = perf_counter()
        self._cache.clear()
        self._evaluations = 0
        repair_diagnostics: list[GeneticRepairDiagnostics] = []
        generation_history: list[dict[str, int | float]] = []
        local_history: list[tuple[float, int, int]] = []
        rng = np.random.default_rng(self.config.random_seed)
        initial_rng_state = rng.bit_generator.state
        seed = self.codec.from_geometry()
        baseline = self._score(seed, selected_notes, retune=False)
        pareto_front: list[_CandidateScore] = []
        local_start_cost = None
        local_passes = 0
        local_evaluations = 0
        archive = self._winner_archive(selected_notes)
        saved = archive.load() if archive is not None else []
        saved_scores: list[_CandidateScore] = []
        scalar_saved: list[tuple[float, ...]] = []
        if self.config.pareto and archive is not None:
            scalar_context = dict(archive.context)
            for key in ("selection_mode", "objective_names", "objective_revision"):
                del scalar_context[key]
            scalar_saved = WinnerArchive(archive.path.parent, scalar_context).load()
        if archive is not None and any(
            len(genome) != len(seed) for genome in [*saved, *scalar_saved]
        ):
            raise ValueError(f"Invalid genome length in genetic winner archive: {archive.path}")

        with ExitStack() as stack:
            executor = None
            workers = self._worker_count()
            if workers > 1:
                executor = stack.enter_context(ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_initialize_worker,
                    initargs=(
                        self.key_config, self.tuning, self.codec.seed_bore,
                        self.codec.seed_layout, self.temperature, self.mouthpiece,
                        self.config,
                    ),
                ))
            if saved or scalar_saved:
                saved_scores = self._evaluate_population(
                    [np.asarray(genome, dtype=float) for genome in [*scalar_saved, *saved]],
                    selected_notes,
                    executor,
                )
                if self.config.pareto:
                    scalar_scores = sorted(
                        saved_scores[:len(scalar_saved)], key=lambda score: score.rank
                    )
                    pareto_scores = saved_scores[len(scalar_saved):]
                    order = (
                        pareto_select(self._objective_matrix(pareto_scores, selected_notes),
                                      len(pareto_scores))
                        if pareto_scores else []
                    )
                    winners = [score.vector for score in scalar_scores] + [
                        pareto_scores[index].vector for index in order
                    ]
                else:
                    winners = [
                        score.vector for score in sorted(saved_scores, key=lambda score: score.rank)
                    ]
                population = self._initial_population(seed, rng, winners)
            else:
                population = self._initial_population(seed, rng)
            try:
                if self.config.pareto:
                    pareto_front = self._evolve_pareto(
                        population, seed, selected_notes, rng, executor, progress_callback,
                        repair_diagnostics, generation_history, local_history, baseline,
                        saved_scores,
                    )
                    best = min(pareto_front, key=lambda score: score.rank)
                    if self.config.local_refinement_passes:
                        evaluations_before = self._evaluations
                        pareto_front, passes = self._refine_pareto(
                            best, pareto_front, selected_notes, executor
                        )
                        local_history.append((
                            best.cost, passes, self._evaluations - evaluations_before
                        ))
                        best = min(pareto_front, key=lambda score: score.rank)
                else:
                    best = self._evolve(
                        population, seed, selected_notes, rng, executor, progress_callback,
                        repair_diagnostics, generation_history, local_history,
                    )
                    if baseline.rank <= best.rank:
                        best = baseline
                    if self.config.local_refinement_passes:
                        start_cost = best.cost
                        evaluations_before = self._evaluations
                        best, passes = self._refine_local(best, selected_notes, executor)
                        local_history.append((start_cost, passes, self._evaluations - evaluations_before))
            finally:
                self._repair_samples = None

        if local_history:
            local_start_cost = local_history[0][0]
            local_passes = sum(row[1] for row in local_history)
            local_evaluations = sum(row[2] for row in local_history)
        if archive is not None:
            if self.config.pareto:
                archive.merge_pareto([
                    (
                        self._individual_key(score.vector), score.rank,
                        tuple(_note_objectives(
                            score, selected_notes, self.config.q_reward_weight,
                            self.config.q_reward_scale,
                        ).values()),
                    )
                    for score in pareto_front
                ])
            else:
                archive.merge([
                    (self._individual_key(score.vector), score.rank)
                    for score in [baseline, *self._cache.values()]
                ])
        best_vector = best.vector
        bore, layout = self.codec.decode(best_vector)
        root_error = best.errors.get("Degree_1")
        root_satisfied = (
            None
            if root_error is None
            else bool(abs(root_error) <= ROOT_TUNING_TOLERANCE_CENTS)
        )
        result = GeneticOptimizationResult(
            bore=bore,
            layout=layout,
            dna=self.codec.physical_dna(best_vector),
            cent_errors=best.errors,
            initial_cost=baseline.cost,
            final_cost=best.cost,
            initial_fitness=baseline.fitness,
            final_fitness=best.fitness,
            generations=self.config.generations,
            evaluations=self._evaluations,
            root_tuning_satisfied=root_satisfied,
            initial_cent_errors=baseline.errors,
            relative_cent_errors=best.relative_errors,
            initial_relative_cent_errors=baseline.relative_errors,
            q_factors=best.q_factors,
            initial_q_factors=baseline.q_factors,
            initial_pitch_cost=baseline.pitch_cost,
            final_pitch_cost=best.pitch_cost,
            initial_q_reward=baseline.q_reward,
            final_q_reward=best.q_reward,
            initial_geometry_penalty=baseline.geometry_penalty,
            final_geometry_penalty=best.geometry_penalty,
            repair_diagnostics=repair_diagnostics,
            local_refinement_start_cost=local_start_cost,
            local_refinement_passes_completed=local_passes,
            local_refinement_evaluations=local_evaluations,
            pareto_front=[
                self._pareto_candidate(score, selected_notes)
                for score in sorted(pareto_front, key=lambda score: score.rank)
            ],
        )
        if self.config.logbook_directory is not None:
            result_data = asdict(result)
            del result_data["logbook_path"]
            result.logbook_path = _write_run_log(
                Path(self.config.logbook_directory),
                {
                    "schema_version": 2,
                    "genome_representation": "bounded_radius_seed_centered_normalized",
                    "started_at_utc": started_at.isoformat(),
                    "elapsed_seconds": perf_counter() - started,
                    "config": asdict(self.config),
                    "archive": {
                        "path": archive.path if archive is not None else None,
                        "context": self._archive_context(selected_notes),
                        "saved_genomes_at_start": saved,
                        "scalar_warm_start_genomes": scalar_saved,
                    },
                    "initial_rng_state": initial_rng_state,
                    "seed_genome": seed,
                    "generation_history": generation_history,
                    "result": result_data,
                },
            )
        return result

    def _evolve(
        self,
        population: np.ndarray,
        seed: np.ndarray,
        selected_notes: tuple[str, ...],
        rng: np.random.Generator,
        executor: ProcessPoolExecutor | None,
        progress_callback: Callable[[int, float, float, int], None] | None,
        repair_diagnostics: list[GeneticRepairDiagnostics],
        generation_history: list[dict[str, int | float]],
        local_history: list[tuple[float, int, int]],
    ) -> _CandidateScore:
        for generation in range(1, self.config.generations + 1):
            scores = self._evaluate_population(population, selected_notes, executor)
            best_index = min(range(len(scores)), key=lambda index: scores[index].rank)
            generation_best = scores[best_index]
            local_passes = local_evaluations = 0
            start_cost = generation_best.cost
            if self.config.local_refinement_passes:
                evaluations_before = self._evaluations
                refined, local_passes = self._refine_local(generation_best, selected_notes, executor)
                local_evaluations = self._evaluations - evaluations_before
                local_history.append((start_cost, local_passes, local_evaluations))
                if refined.rank < generation_best.rank:
                    population[best_index] = refined.vector
                    scores[best_index] = refined
                    generation_best = refined
            generation_history.append({
                "generation": generation,
                "best_cost": generation_best.cost,
                "best_fitness": generation_best.fitness,
                "unique_candidates_scored": self._evaluations,
                "local_refinement_start_cost": start_cost,
                "local_refinement_passes_completed": local_passes,
                "local_refinement_evaluations": local_evaluations,
            })
            if progress_callback is not None:
                progress_callback(
                    generation,
                    generation_best.cost,
                    generation_best.fitness,
                    self._evaluations,
                )
            elite_indices = sorted(
                range(len(population)), key=lambda index: scores[index].rank
            )[: self.config.elite_count]
            next_population = [population[index].copy() for index in elite_indices]
            seen = {self._individual_key(candidate) for candidate in next_population}
            samples: list[tuple[np.ndarray, np.ndarray]] = []
            self._repair_samples = samples
            duplicate_count = 0
            block_costs = self._breeding_costs(scores)
            while len(next_population) < self.config.population_size:
                child = self._specialist_child(
                    population, scores, block_costs, rng
                )
                key = self._individual_key(child)
                if key in seen:
                    duplicate_count += 1
                    child = self._new_random_individual(seed, rng, seen)
                else:
                    seen.add(key)
                next_population.append(child)
            self._repair_samples = None
            if samples:
                repair_diagnostics.append(
                    self._summarize_repair(generation, seed, duplicate_count, samples)
                )
            population = np.asarray(next_population)

        return min(
            self._evaluate_population(population, selected_notes, executor),
            key=lambda score: score.rank,
        )


def optimize_geometry_genetically(
    key_config: WhistleKeyConfig,
    bore: TaperedBoreGeometry,
    layout: ToneholeLayout,
    tuning: TuningProfile,
    temperature: float = DEFAULT_TEMPERATURE,
    mouthpiece: MouthpieceGeometry | None = None,
    config: GeneticAlgorithmConfig | None = None,
    notes: Sequence[str] | None = None,
    progress_callback: Callable[[int, float, float, int], None] | None = None,
) -> GeneticOptimizationResult:
    """Optimize a geometry seed using a NumPy-based genetic search."""
    return GeneticGeometryOptimizer(
        key_config=key_config,
        tuning=tuning,
        bore=bore,
        layout=layout,
        temperature=temperature,
        mouthpiece=mouthpiece,
        config=config,
    ).optimize(notes, progress_callback=progress_callback)
