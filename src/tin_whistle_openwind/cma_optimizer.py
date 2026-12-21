"""BIPOP-CMA-ES optimization and Pareto selection for whistle geometries."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import cma
import numpy as np

from .genome import (
    GenomeParameters,
    N_PARAMETERS,
    SimplifiedBoreGenome,
    snap_geometry_to_grid,
)
from .geometry import (
    DEFAULT_TEMPERATURE,
    MouthpieceGeometry,
    TaperedBoreGeometry,
)
from .keys import WhistleKeyConfig
from .optimizer import ROOT_TUNING_TOLERANCE_CENTS, ToneholeLayout
from .scoring import CandidateScore, GeometryScorer
from .tuning import DEGREE_LABELS, SECOND_REGISTER_FINGERINGS, TuningProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CMAAlgorithmConfig:
    """Geometry, scoring, and BIPOP evaluation settings."""

    max_evaluations: int = 5000
    population_size: int | None = None
    workers: int = 4
    sigma0: float = 0.25
    restarts: int = 12
    bipop: bool = True
    tolx: float = 1e-7
    tolfun: float = 1e-7
    tolfunhist: float = 1e-8
    tolflatfitness: int = 100
    tolstagnation: int = 150
    openwind_points: int = 601
    random_seed: int | None = 67
    logbook_directory: Path | str | None = None
    r_mouthpiece_m: float = 0.0065
    r_min_m: float = 0.0040
    r_ceiling_m: float = 0.0075
    l_endhole_m: float = 0.020
    wall_thickness_m: float = 0.0022
    min_hole_spacing_m: float = 0.018
    min_foot_clearance_m: float = 0.030
    target_max_d_out_m: float = 0.0060
    d_out_penalty_weight: float = 0.0
    include_second_register: bool = True
    q_reward_weight: float = 1.0
    q_reward_scale: float = 40.0
    root_relative_q: bool = True
    lower_register_rms_limit_cents: float = 0.0
    lower_register_worst_limit_cents: float = 0.0
    lower_register_penalty_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_evaluations, int) or self.max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer.")
        if self.population_size is not None and (
            not isinstance(self.population_size, int) or self.population_size < 2
        ):
            raise ValueError("population_size must be None or an integer of at least two.")
        if not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError("workers must be a positive integer.")
        if not np.isfinite(self.sigma0) or self.sigma0 <= 0:
            raise ValueError("sigma0 must be finite and positive.")
        if not isinstance(self.restarts, int) or self.restarts < 0:
            raise ValueError("restarts must be a non-negative integer.")
        for name in ("tolx", "tolfun", "tolfunhist"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.tolflatfitness, int) or self.tolflatfitness < 0:
            raise ValueError("tolflatfitness must be a non-negative integer.")
        if not isinstance(self.tolstagnation, int) or self.tolstagnation < 0:
            raise ValueError("tolstagnation must be a non-negative integer.")
        if not isinstance(self.openwind_points, int) or self.openwind_points < 201:
            raise ValueError("openwind_points must be an integer of at least 201.")
        if self.bipop and self.restarts == 0:
            raise ValueError("BIPOP requires at least one restart.")
        if self.r_min_m >= self.r_ceiling_m:
            raise ValueError("r_min_m must be smaller than r_ceiling_m.")
        if not np.isfinite(self.q_reward_weight) or self.q_reward_weight < 0:
            raise ValueError("q_reward_weight must be finite and non-negative.")
        if not np.isfinite(self.q_reward_scale) or self.q_reward_scale <= 0:
            raise ValueError("q_reward_scale must be finite and positive.")
        if not np.isfinite(self.d_out_penalty_weight) or self.d_out_penalty_weight < 0:
            raise ValueError("d_out_penalty_weight must be finite and non-negative.")
        for name in (
            "lower_register_rms_limit_cents",
            "lower_register_worst_limit_cents",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if (
            not np.isfinite(self.lower_register_penalty_weight)
            or self.lower_register_penalty_weight < 0
        ):
            raise ValueError("lower_register_penalty_weight must be finite and non-negative.")


@dataclass(frozen=True)
class BIPOPGenerationProgress:
    generation: int
    evaluations: int
    valid_candidates: int
    invalid_candidates: int
    best_cost: float
    mean_cost: float
    sigma: float
    population_size: int
    plot_prefix: str


@dataclass
class BIPOPOptimizationResult:
    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    parameters: dict[str, float]
    vector: np.ndarray
    initial_cost: float
    initial_pitch_cost: float
    initial_pitch_cost_oct1: float
    initial_pitch_cost_oct2: float
    initial_q_reward: float
    initial_d_out_penalty: float
    initial_geometry_penalty: float
    initial_cent_errors: dict[str, float]
    initial_relative_cent_errors: dict[str, float]
    initial_q_factors: dict[str, float | None]
    final_cost: float
    final_pitch_cost: float
    final_pitch_cost_oct1: float
    final_pitch_cost_oct2: float
    final_q_reward: float
    final_d_out_penalty: float
    final_geometry_penalty: float
    cent_errors: dict[str, float]
    relative_cent_errors: dict[str, float]
    q_factors: dict[str, float | None]
    q_min: float | None
    root_tuning_satisfied: bool | None
    evaluations: int
    valid_candidates: int
    invalid_candidates: int
    validation_evaluations: int
    generations: int
    stop_reason: str
    pareto_archive: list[dict[str, Any]]
    search_pareto_front: list[dict[str, Any]]
    pareto_front: list[dict[str, Any]]
    logbook_path: Path | None = None

    @property
    def improved(self) -> bool:
        return self.final_cost < self.initial_cost - 1e-6


class _EvaluationBudgetReached(Exception):
    """Stop fmin2 before an objective call exceeds the global evaluation budget."""


@dataclass
class _EvaluationCounter:
    maximum: int
    calls: int = 0
    invalid: int = 0

    def reserve(self) -> None:
        if self.calls >= self.maximum:
            raise _EvaluationBudgetReached
        self.calls += 1


_worker_scorer: GeometryScorer | None = None
_worker_notes: tuple[str, ...] = ()


def _initialize_worker(scorer: GeometryScorer, notes: tuple[str, ...]) -> None:
    global _worker_scorer, _worker_notes
    _worker_scorer = scorer
    _worker_notes = notes


def _evaluate_worker(vector: np.ndarray) -> tuple[CandidateScore | None, str | None]:
    if _worker_scorer is None:
        raise RuntimeError("The evaluation worker was not initialized.")
    try:
        return _worker_scorer.evaluate(vector, _worker_notes), None
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def make_x0_sampler(
    seed_vector: np.ndarray, random_seed: int | None = None
) -> Callable[[], np.ndarray]:
    """Return the seed once, then deterministic random restart centers in [0.1, 0.9]."""
    seed = SimplifiedBoreGenome.repair(seed_vector)
    rng = np.random.default_rng(random_seed)
    first_call = True

    def sample_x0() -> np.ndarray:
        nonlocal first_call
        if first_call:
            first_call = False
            return seed.copy()
        return rng.uniform(0.1, 0.9, size=N_PARAMETERS)

    return sample_x0


def _record_from_score(
    vector: np.ndarray,
    score: CandidateScore,
    parameters: GenomeParameters,
) -> dict[str, Any]:
    return {
        "vector": np.asarray(vector, dtype=float).tolist(),
        "params": parameters.as_dict(),
        "total_cost": float(score.cost),
        "pitch_cost": float(score.pitch_cost),
        "pitch_cost_oct1": float(score.pitch_cost_oct1),
        "pitch_cost_oct2": float(score.pitch_cost_oct2),
        "q_reward": float(score.q_reward),
        "outer_diameter_penalty": float(score.d_out_penalty),
        "geometry_penalty": float(score.geometry_penalty),
        "penalties": float(score.d_out_penalty + score.geometry_penalty),
        "cent_errors": dict(score.errors),
        "relative_cent_errors": dict(score.relative_errors),
        "q_factors": dict(score.q_factors),
        "Q_min": score.q_min,
    }


def _parameters_from_record(record: Mapping[str, Any]) -> GenomeParameters:
    values = record["params"]
    return GenomeParameters(
        body_length_m=float(values["L_body"]),
        bore_radii_m=tuple(float(values[name]) for name in (
            "r_split", "r_pre_end", "r_end"
        )),
        positions_m=tuple(float(values[f"x_{i}"]) for i in range(1, 7)),
        r_outer_m=tuple(float(values[f"r_outer_{i}"]) for i in range(1, 7)),
        r_inner_m=tuple(float(values[f"r_inner_{i}"]) for i in range(1, 7)),
        bore_hole_radii_m=tuple(float(values[f"r_bore_hole_{i}"]) for i in range(1, 7)),
        wall_thicknesses_m=tuple(float(values[f"wall_thickness_{i}"]) for i in range(1, 7)),
    )


def evaluate_whistle(
    vector: np.ndarray,
    scorer: GeometryScorer,
    notes: Sequence[str],
    pareto_archive: list[dict[str, Any]],
) -> float:
    """Return scalar cost, archive valid candidates, and signal failed simulations as NaN."""
    try:
        score = scorer.evaluate(vector, notes)
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return float("nan")
    parameters = scorer.genome.parameters_from_genome(vector)
    pareto_archive.append(_record_from_score(vector, score, parameters))
    return float(score.cost)


def _pareto_objectives(candidate: Mapping[str, Any]) -> tuple[float, float, float, float]:
    q_reward = float(candidate["q_reward"])
    penalty = float(candidate["penalties"]) if "penalties" in candidate else (
        float(candidate["outer_diameter_penalty"])
        + float(candidate["geometry_penalty"])
    )
    objectives = (
        float(candidate["pitch_cost_oct1"]),
        float(candidate["pitch_cost_oct2"]),
        -q_reward,
        penalty,
    )
    if not all(np.isfinite(value) for value in objectives):
        raise ValueError("Pareto objectives must all be finite.")
    return objectives


def extract_pareto_front(
    archive: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return stable, unique candidates not dominated on four minimization objectives."""
    candidates = [dict(candidate) for candidate in archive]
    objectives = [_pareto_objectives(candidate) for candidate in candidates]

    def dominates(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
        return all(a <= b for a, b in zip(left, right)) and any(
            a < b for a, b in zip(left, right)
        )

    front: list[dict[str, Any]] = []
    front_objectives: list[tuple[float, ...]] = []
    seen_vectors: set[tuple[float, ...]] = set()
    for candidate, objective in zip(candidates, objectives):
        vector = candidate.get("vector")
        key = tuple(float(value) for value in vector) if vector is not None else objective
        if key in seen_vectors:
            continue
        seen_vectors.add(key)
        if any(dominates(other, objective) for other in objectives):
            continue
        front = [
            existing for existing, existing_objective in zip(front, front_objectives)
            if not dominates(objective, existing_objective)
        ]
        front_objectives = [
            existing_objective for existing_objective in front_objectives
            if not dominates(objective, existing_objective)
        ]
        front.append(candidate)
        front_objectives.append(objective)
    return front


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} in the BIPOP log.")


def _write_run_log(directory: Path, payload: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.json"
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".bipop-run-", suffix=".tmp", delete=False,
        ) as file:
            temporary = file.name
            json.dump(payload, file, default=_json_value, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return path


class BIPOPGeometryOptimizer:
    def __init__(
        self,
        key_config: WhistleKeyConfig,
        tuning: TuningProfile,
        mouthpiece: MouthpieceGeometry | None = None,
        config: CMAAlgorithmConfig | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self.config = config or CMAAlgorithmConfig()
        self.key_config = key_config
        self.tuning = tuning
        self.mouthpiece = mouthpiece
        self.temperature = temperature
        self.scorer = GeometryScorer(
            key_config, tuning, mouthpiece, self.config, temperature
        )
        self.genome = self.scorer.genome

    def _selected_notes(self, notes: Sequence[str] | None) -> tuple[str, ...]:
        available = list(DEGREE_LABELS)
        if self.config.include_second_register:
            available.extend(
                note for note in SECOND_REGISTER_FINGERINGS if note not in available
            )
        selected = tuple(available if notes is None else notes)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("At least one distinct tuning note is required.")
        unknown = set(selected) - set(available)
        if unknown:
            raise ValueError(f"Unknown tuning notes: {sorted(unknown)}.")
        return selected

    def run_bipop_optimization(
        self,
        seed_bore: TaperedBoreGeometry,
        seed_layout: ToneholeLayout,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[BIPOPGenerationProgress], None] | None = None,
    ) -> BIPOPOptimizationResult:
        selected_notes = self._selected_notes(notes)
        seed_parameters = self.genome.parameters_from_geometry(seed_bore, seed_layout)
        seed_vector = self.genome.encode_genome(seed_parameters)
        archive: list[dict[str, Any]] = []
        counter = _EvaluationCounter(self.config.max_evaluations)
        started = perf_counter()
        started_at = datetime.now(timezone.utc)
        generation = 0
        pycma_result = None
        stop_reason = "completed"
        with tempfile.TemporaryDirectory(prefix="whistle-cma-") as plot_directory:
            plot_prefix = str(Path(plot_directory) / "cma-")
            with ProcessPoolExecutor(
                max_workers=self.config.workers,
                initializer=_initialize_worker,
                initargs=(self.scorer, selected_notes),
            ) as executor:
                def evaluate_batch(vectors: Sequence[np.ndarray]) -> list[float]:
                    remaining = counter.maximum - counter.calls
                    accepted = list(vectors[:remaining])
                    for _ in accepted:
                        counter.reserve()
                    results = executor.map(_evaluate_worker, accepted)
                    costs: list[float] = []
                    for vector, (score, error) in zip(accepted, results):
                        if score is None:
                            counter.invalid += 1
                            logger.warning("Acoustic evaluation failed: %s", error)
                            costs.append(float("nan"))
                        else:
                            parameters = self.genome.parameters_from_genome(vector)
                            archive.append(_record_from_score(vector, score, parameters))
                            costs.append(float(score.cost))
                    if len(accepted) < len(vectors):
                        raise _EvaluationBudgetReached
                    return costs

                def objective(vector: np.ndarray) -> float:
                    return evaluate_batch([vector])[0]

                def parallel_objective(
                    vectors: Sequence[np.ndarray] | np.ndarray,
                ) -> list[float] | float:
                    if isinstance(vectors, np.ndarray) and vectors.ndim == 1:
                        return objective(vectors)
                    return evaluate_batch(vectors)

                def on_generation(strategy: Any) -> None:
                    nonlocal generation
                    generation += 1
                    if progress_callback is not None:
                        # fmin2 calls callbacks before its own logger.add().
                        strategy.logger.modulo = 1
                        strategy.logger.add()
                        strategy.logger.modulo = 0
                        progress_callback(BIPOPGenerationProgress(
                            generation=generation,
                            evaluations=counter.calls,
                            valid_candidates=len(archive),
                            invalid_candidates=counter.invalid,
                            best_cost=min(float(item["total_cost"]) for item in archive),
                            mean_cost=float(np.mean(strategy.fit.fit)),
                            sigma=float(strategy.sigma),
                            population_size=int(strategy.popsize),
                            plot_prefix=plot_prefix,
                        ))

                options: dict[str, Any] = {
                    "bounds": [0.0, 1.0],
                    "maxfevals": self.config.max_evaluations,
                    "verb_time": 0,
                    "verbose": -9,
                    "verb_disp": 0,
                    "verb_log": 1 if progress_callback is not None else 0,
                    "verb_filenameprefix": plot_prefix,
                    "tolx": self.config.tolx,
                    "tolfun": self.config.tolfun,
                    "tolfunhist": self.config.tolfunhist,
                    "tolflatfitness": self.config.tolflatfitness,
                    "tolstagnation": self.config.tolstagnation,
                    "tolxstagnation": False,
                }
                if self.config.population_size is not None:
                    options["popsize"] = self.config.population_size
                if self.config.random_seed is not None:
                    options["seed"] = self.config.random_seed

                try:
                    _, pycma_result = cma.fmin2(
                        objective,
                        make_x0_sampler(seed_vector, self.config.random_seed),
                        self.config.sigma0,
                        options=options,
                        restarts=self.config.restarts,
                        incpopsize=2,
                        restart_from_best=False,
                        bipop=self.config.bipop,
                        eval_initial_x=True,
                        parallel_objective=parallel_objective,
                        callback=on_generation,
                    )
                    stops = pycma_result.stop()
                    if stops:
                        stop_reason = "pycma_stop: " + ", ".join(sorted(stops))
                except _EvaluationBudgetReached:
                    stop_reason = "global_evaluation_budget"

        if not archive:
            raise RuntimeError("BIPOP produced no valid candidates to select.")
        raw_front = extract_pareto_front(archive)
        snapped_archive: list[dict[str, Any]] = []
        validation_evaluations = 0
        seen_snapped: set[tuple[float, ...]] = set()
        for candidate in raw_front:
            vector = np.asarray(candidate["vector"], dtype=float)
            parameters = self.genome.parameters_from_genome(vector)
            snapped = snap_geometry_to_grid(parameters, self.genome)
            snapped_key = (
                snapped.body_length_m,
                *snapped.bore_radii_m,
                *snapped.positions_m,
                *snapped.r_outer_m,
                *snapped.r_inner_m,
            )
            if snapped_key in seen_snapped:
                continue
            seen_snapped.add(snapped_key)
            validation_evaluations += 1
            snapped_vector = self.genome.encode_genome(snapped)
            try:
                score = self.scorer.score_parameters(snapped, selected_notes)
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                continue
            snapped_archive.append(_record_from_score(snapped_vector, score, snapped))
        final_front = extract_pareto_front(snapped_archive)
        if not final_front:
            raise RuntimeError("No snapped Pareto candidate could be re-simulated.")
        best_record = min(final_front, key=lambda item: float(item["total_cost"]))
        best_parameters = _parameters_from_record(best_record)
        best_geometry = self.genome.geometry_from_parameters(best_parameters)

        initial_record = next(
            (
                item for item in archive
                if np.allclose(item["vector"], seed_vector, rtol=0.0, atol=1e-12)
            ),
            archive[0],
        )
        root_error = best_record["cent_errors"].get("Degree_1")
        result = BIPOPOptimizationResult(
            bore=best_geometry.bore,
            layout=best_geometry.layout,
            parameters=best_parameters.as_dict(),
            vector=np.asarray(best_record["vector"], dtype=float),
            initial_cost=float(initial_record["total_cost"]),
            initial_pitch_cost=float(initial_record["pitch_cost"]),
            initial_pitch_cost_oct1=float(initial_record["pitch_cost_oct1"]),
            initial_pitch_cost_oct2=float(initial_record["pitch_cost_oct2"]),
            initial_q_reward=float(initial_record["q_reward"]),
            initial_d_out_penalty=float(initial_record["outer_diameter_penalty"]),
            initial_geometry_penalty=float(initial_record["geometry_penalty"]),
            initial_cent_errors=dict(initial_record["cent_errors"]),
            initial_relative_cent_errors=dict(initial_record["relative_cent_errors"]),
            initial_q_factors=dict(initial_record["q_factors"]),
            final_cost=float(best_record["total_cost"]),
            final_pitch_cost=float(best_record["pitch_cost"]),
            final_pitch_cost_oct1=float(best_record["pitch_cost_oct1"]),
            final_pitch_cost_oct2=float(best_record["pitch_cost_oct2"]),
            final_q_reward=float(best_record["q_reward"]),
            final_d_out_penalty=float(best_record["outer_diameter_penalty"]),
            final_geometry_penalty=float(best_record["geometry_penalty"]),
            cent_errors=dict(best_record["cent_errors"]),
            relative_cent_errors=dict(best_record["relative_cent_errors"]),
            q_factors=dict(best_record["q_factors"]),
            q_min=best_record["Q_min"],
            root_tuning_satisfied=(
                None if root_error is None
                else abs(float(root_error)) <= ROOT_TUNING_TOLERANCE_CENTS
            ),
            evaluations=counter.calls,
            valid_candidates=len(archive),
            invalid_candidates=counter.invalid,
            validation_evaluations=validation_evaluations,
            generations=generation,
            stop_reason=stop_reason,
            pareto_archive=archive,
            search_pareto_front=raw_front,
            pareto_front=final_front,
        )
        if self.config.logbook_directory is not None:
            result.logbook_path = _write_run_log(
                Path(self.config.logbook_directory),
                {
                    "schema_version": 1,
                    "algorithm": "BIPOP-CMA-ES",
                    "started_at_utc": started_at.isoformat(),
                    "elapsed_seconds": perf_counter() - started,
                    "config": asdict(self.config),
                    "selected_notes": selected_notes,
                    "evaluations": counter.calls,
                    "invalid_evaluations": counter.invalid,
                    "stop_reason": stop_reason,
                    "pareto_archive": archive,
                    "search_pareto_front": raw_front,
                    "snapped_pareto_front": final_front,
                },
            )
        return result


def run_bipop_optimization(
    seed_bore: TaperedBoreGeometry,
    seed_layout: ToneholeLayout,
    *,
    key_config: WhistleKeyConfig,
    tuning: TuningProfile,
    mouthpiece: MouthpieceGeometry | None = None,
    config: CMAAlgorithmConfig | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    notes: Sequence[str] | None = None,
    progress_callback: Callable[[BIPOPGenerationProgress], None] | None = None,
) -> BIPOPOptimizationResult:
    """Run seeded BIPOP-CMA-ES and return a snapped, re-simulated Pareto result."""
    optimizer = BIPOPGeometryOptimizer(
        key_config, tuning, mouthpiece, config=config, temperature=temperature
    )
    return optimizer.run_bipop_optimization(
        seed_bore, seed_layout, notes=notes, progress_callback=progress_callback
    )
