"""Scalar CMA-ES optimization of the simplified 22-parameter whistle genome."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import cma
import numpy as np

from .genome import (
    LOWER, N_PARAMETERS, PARAMETER_NAMES, RESOLUTION, UPPER, SimplifiedBoreGenome,
)
from .geometry import DEFAULT_TEMPERATURE, MouthpieceGeometry, TaperedBoreGeometry
from .keys import WhistleKeyConfig, pipe_length_m
from .optimizer import ROOT_TUNING_TOLERANCE_CENTS, ToneholeLayout
from .scoring import CandidateScore, GeometryScorer, vector_key
from .tuning import DEGREE_LABELS, SECOND_REGISTER_FINGERINGS, TuningProfile

LOCAL_STEP = RESOLUTION / (UPPER - LOWER)


@dataclass(frozen=True)
class CMAAlgorithmConfig:
    """Search, geometry-constant, penalty and scoring settings for the CMA-ES run."""

    population_size: int = 20
    generations: int = 100
    max_evaluations: int = 3000
    sigma: float = 0.2
    random_seed: int | None = None
    workers: int | None = None
    local_refinement_passes: int = 0
    logbook_directory: Path | str | None = None
    r_mouthpiece_m: float = 0.0065
    r_min_m: float = 0.0040
    l_endhole_m: float = 0.020
    wall_thickness_m: float = 0.0027
    min_hole_spacing_m: float = 0.018
    min_foot_clearance_m: float = 0.030
    target_max_d_out_m: float = 0.0060
    d_out_penalty_weight: float = 5.0
    include_second_register: bool = True
    q_reward_weight: float = 1.0
    q_reward_scale: float = 40.0
    root_relative_q: bool = True

    def __post_init__(self) -> None:
        for name in ("population_size", "generations", "max_evaluations"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive.")
        if (
            not isinstance(self.local_refinement_passes, int)
            or self.local_refinement_passes < 0
        ):
            raise ValueError("local_refinement_passes must be a non-negative integer.")
        if self.workers is not None and self.workers < 1:
            raise ValueError("workers must be positive.")
        if not np.isfinite(self.q_reward_weight) or self.q_reward_weight < 0:
            raise ValueError("q_reward_weight must be finite and non-negative.")
        if not np.isfinite(self.q_reward_scale) or self.q_reward_scale <= 0:
            raise ValueError("q_reward_scale must be finite and positive.")
        if self.d_out_penalty_weight < 0:
            raise ValueError("d_out_penalty_weight must be non-negative.")


@dataclass
class CMAOptimizationResult:
    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    vector: np.ndarray
    parameters: dict[str, float]
    x_split_m: float
    initial_cost: float
    final_cost: float
    initial_pitch_cost: float
    final_pitch_cost: float
    initial_q_reward: float
    final_q_reward: float
    initial_d_out_penalty: float
    final_d_out_penalty: float
    initial_geometry_penalty: float
    final_geometry_penalty: float
    initial_cent_errors: dict[str, float]
    cent_errors: dict[str, float]
    initial_relative_cent_errors: dict[str, float]
    relative_cent_errors: dict[str, float]
    initial_q_factors: dict[str, float | None]
    q_factors: dict[str, float | None]
    root_tuning_satisfied: bool | None
    generations: int
    evaluations: int
    local_refinement_passes_completed: int
    local_refinement_evaluations: int
    stop_reason: str
    logbook_path: Path | None = None
    resumed: bool = False
    total_generations: int = 0
    total_evaluations: int = 0
    resume_sigma_requested: float | None = None
    resume_sigma_applied: float | None = None
    resume_sigma_pending: float | None = None

    @property
    def improved(self) -> bool:
        return self.final_cost < self.initial_cost - 1e-6

    @property
    def cost_reduction(self) -> float:
        return float(self.initial_cost - self.final_cost)

    @property
    def pitch_cost_reduction(self) -> float:
        return float(self.initial_pitch_cost - self.final_pitch_cost)

    @property
    def q_reward_increase(self) -> float:
        return float(self.final_q_reward - self.initial_q_reward)

    @property
    def penalty_reduction(self) -> float:
        initial_penalty = self.initial_d_out_penalty + self.initial_geometry_penalty
        final_penalty = self.final_d_out_penalty + self.final_geometry_penalty
        return float(initial_penalty - final_penalty)

    @property
    def cost_reduction_decomposition(self) -> dict[str, float]:
        """Explain cost reduction by pitch improvement, Q benefit and penalty removal."""
        return {
            "pitch_cost_reduction": self.pitch_cost_reduction,
            "q_reward_increase": self.q_reward_increase,
            "penalty_reduction": self.penalty_reduction,
        }


@dataclass(frozen=True)
class CMAGenerationProgress:
    """Live per-generation diagnostics, with execution and session counters."""

    generation: int
    total_generation: int
    best_cost: float
    unique_candidates_scored: int
    total_unique_candidates_scored: int
    local_refinement_passes_completed: int
    local_refinement_evaluations: int
    sigma_used: float
    population_cost_min: float
    population_cost_median: float
    population_cost_max: float


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} in CMA run log.")


def _write_run_log(directory: Path, payload: dict[str, Any]) -> Path:
    serialized = json.dumps(payload, default=_json_value, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.json"
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".cma-run-", suffix=".tmp", delete=False,
        ) as file:
            temporary = file.name
            file.write(serialized)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return path


_worker_scorer: GeometryScorer | None = None


def _initialize_worker(
    key_config: WhistleKeyConfig, tuning: TuningProfile,
    mouthpiece: MouthpieceGeometry | None, config: CMAAlgorithmConfig, temperature: float,
) -> None:
    global _worker_scorer
    _worker_scorer = GeometryScorer(key_config, tuning, mouthpiece, config, temperature)


def _score_in_worker(task: tuple[np.ndarray, tuple[str, ...]]) -> CandidateScore:
    if _worker_scorer is None:
        raise RuntimeError("CMA worker is not initialized.")
    vector, notes = task
    return _worker_scorer.score(vector, notes)


@dataclass
class _CMASession:
    strategy: cma.CMAEvolutionStrategy
    baseline: CandidateScore
    best: CandidateScore
    seed: np.ndarray
    notes: tuple[str, ...]
    config: CMAAlgorithmConfig
    generations: int = 0
    pending_samples: list[np.ndarray] | None = None
    pending_resume_sigma: float | None = None


class CMAGeometryOptimizer:
    """Minimize pitch/Q cost plus penalties, carrying the best-so-far in each population."""

    def __init__(
        self,
        key_config: WhistleKeyConfig,
        tuning: TuningProfile,
        mouthpiece: MouthpieceGeometry | None = None,
        config: CMAAlgorithmConfig | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        seed_vector: np.ndarray | None = None,
    ) -> None:
        self.config = config or CMAAlgorithmConfig()
        self.key_config = key_config
        self.tuning = tuning
        self.mouthpiece = mouthpiece
        self.temperature = temperature
        self._scorer = GeometryScorer(key_config, tuning, mouthpiece, self.config, temperature)
        self.genome: SimplifiedBoreGenome = self._scorer.genome
        if seed_vector is None:
            seed_vector = self.genome.default_vector(pipe_length_m(key_config))
        elif len(seed_vector) != N_PARAMETERS:
            raise ValueError(f"seed_vector must have {N_PARAMETERS} entries.")
        self.seed_vector = self.genome.repair(np.asarray(seed_vector, dtype=float))
        self._session: _CMASession | None = None

    def seed_from_geometry(self, bore: TaperedBoreGeometry, layout: ToneholeLayout) -> None:
        """Seed the search from an existing bore and six-hole layout."""
        heights = np.asarray([hole.wall_thickness_m for hole in layout.holes], dtype=float)
        if heights.size == 0 or not np.all(np.isfinite(heights)) or np.any(heights <= 0.0):
            raise ValueError("Seed toneholes must have finite, positive wall thickness.")
        if not np.allclose(heights, heights[0], rtol=1e-9, atol=1e-12):
            raise ValueError("CMA-ES requires one fixed wall thickness for all seed toneholes.")
        if not np.isclose(
            self.config.wall_thickness_m, float(heights[0]), rtol=1e-9, atol=1e-12
        ):
            self.config = replace(
                self.config, wall_thickness_m=float(heights[0])
            )
            self._scorer = GeometryScorer(
                self.key_config,
                self.tuning,
                self.mouthpiece,
                self.config,
                self.temperature,
            )
            self.genome = self._scorer.genome
        self.seed_vector = self.genome.repair(self.genome.from_geometry(bore, layout))

    def _worker_count(self) -> int:
        if self.config.workers is None:
            available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
            workers = max(1, available - 1)
        else:
            workers = self.config.workers
        limit = 61 if sys.platform == "win32" else self.config.population_size
        return min(workers, self.config.population_size, limit)

    def _evaluate_population(
        self, population: Sequence[np.ndarray], notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None,
    ) -> list[CandidateScore]:
        scorer = self._scorer
        if executor is None:
            return [scorer.evaluate(candidate, notes) for candidate in population]
        keys = []
        uncached: dict[tuple[float, ...], np.ndarray] = {}
        for candidate in population:
            candidate = self.genome.repair(candidate)
            key = vector_key(candidate)
            keys.append(key)
            if key not in scorer.cache:
                uncached[key] = candidate
        results = executor.map(_score_in_worker, ((c, notes) for c in uncached.values()))
        for key, result in zip(uncached, results):
            scorer.cache[key] = result
            scorer.evaluations += 1
        return [scorer.cache[key] for key in keys]

    def _neighbors(self, vector: np.ndarray) -> list[np.ndarray]:
        neighbors: dict[tuple[float, ...], np.ndarray] = {}
        own_key = vector_key(vector)
        for index in range(N_PARAMETERS):
            for direction in (-1, 1):
                proposal = vector.copy()
                proposal[index] += direction * LOCAL_STEP[index]
                repaired = self.genome.repair(proposal)
                key = vector_key(repaired)
                if key != own_key:
                    neighbors[key] = repaired
        return list(neighbors.values())

    def _refine(
        self, best: CandidateScore, notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None, passes: int, evaluation_limit: float,
    ) -> tuple[CandidateScore, int, int]:
        """Greedy grid-neighbor passes; returns the best score, passes run and evaluations."""
        scorer = self._scorer
        before = scorer.evaluations
        completed = 0
        for _ in range(passes):
            remaining = evaluation_limit - scorer.evaluations
            selected = []
            for neighbor in self._neighbors(best.vector):
                if vector_key(neighbor) not in scorer.cache:
                    if remaining <= 0:
                        continue
                    remaining -= 1
                selected.append(neighbor)
            if not selected:
                break
            completed += 1
            candidate = min(
                self._evaluate_population(selected, notes, executor), key=lambda s: s.cost
            )
            if candidate.cost >= best.cost:
                break
            best = candidate
        return best, completed, scorer.evaluations - before

    def _start_session(self, notes: tuple[str, ...]) -> _CMASession:
        scorer = self._scorer
        scorer.cache.clear()
        scorer.evaluations = 0
        baseline = scorer.evaluate(self.seed_vector, notes)
        rng = np.random.default_rng(self.config.random_seed)
        strategy = cma.CMAEvolutionStrategy(
            self.seed_vector, self.config.sigma,
            {
                "popsize": self.config.population_size,
                "bounds": [0.0, 1.0],
                "randn": lambda *shape: rng.standard_normal(shape),
                "seed": np.nan,
                "verbose": -9,
                "verb_log": 0,
            },
        )
        return _CMASession(strategy, baseline, baseline, self.seed_vector, notes, self.config)

    def optimize(
        self,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[int, float, int], None] | None = None,
        *,
        resume: bool = False,
        diagnostics_callback: Callable[[CMAGenerationProgress], None] | None = None,
        resume_sigma: float | None = None,
        local_refinement_passes: int | None = None,
    ) -> CMAOptimizationResult:
        if resume_sigma is not None:
            if (
                isinstance(resume_sigma, bool)
                or not isinstance(resume_sigma, Real)
                or not np.isfinite(resume_sigma)
                or resume_sigma <= 0
            ):
                raise ValueError("resume_sigma must be finite and positive.")
            if not resume:
                raise ValueError("resume_sigma requires resume=True.")
        if local_refinement_passes is not None and (
            not isinstance(local_refinement_passes, int)
            or isinstance(local_refinement_passes, bool)
            or local_refinement_passes < 0
        ):
            raise ValueError("local_refinement_passes must be a non-negative integer.")
        refinement_passes = (
            self.config.local_refinement_passes
            if local_refinement_passes is None
            else local_refinement_passes
        )
        available = list(DEGREE_LABELS)
        if self.config.include_second_register:
            available.extend(note for note in SECOND_REGISTER_FINGERINGS if note not in available)
        selected_notes = tuple(available if notes is None else notes)
        if not selected_notes or len(set(selected_notes)) != len(selected_notes):
            raise ValueError("At least one distinct tuning note is required.")
        unknown = set(selected_notes) - set(available)
        if unknown:
            raise ValueError(f"Unknown tuning notes: {sorted(unknown)}.")
        if resume and self._session is not None:
            if selected_notes != self._session.notes or self.config != self._session.config:
                raise ValueError("CMA notes or configuration changed; use resume=False to restart.")

        started_at = datetime.now(timezone.utc)
        started = perf_counter()
        scorer = self._scorer
        resumed = resume and self._session is not None
        if not resumed:
            self._session = self._start_session(selected_notes)
        session = self._session
        assert session is not None
        if resumed and resume_sigma is not None:
            session.pending_resume_sigma = float(resume_sigma)
        baseline, strategy = session.baseline, session.strategy
        start_cost = session.best.cost
        evaluations_before = scorer.evaluations if resumed else 0
        evaluation_limit = evaluations_before + self.config.max_evaluations
        generations_before = session.generations
        history = []
        local_passes = local_evaluations = 0
        completed = 0
        resume_sigma_applied = None
        stop_reason = "generation_limit"
        diagnostics = self.config.logbook_directory is not None or diagnostics_callback is not None
        with ExitStack() as stack:
            executor = None
            workers = self._worker_count()
            if workers > 1:
                executor = stack.enter_context(ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_initialize_worker,
                    initargs=(
                        scorer.key_config, scorer.tuning, scorer.mouthpiece,
                        self.config, scorer.temperature,
                    ),
                ))
            for generation in range(1, self.config.generations + 1):
                if session.pending_samples is None and session.pending_resume_sigma is not None:
                    strategy.sigma = session.pending_resume_sigma
                    resume_sigma_applied = session.pending_resume_sigma
                    session.pending_resume_sigma = None
                # The injected incumbent flattens tolFunHist; a requested sigma reset also
                # resumes past tolflatfitness so the new exploration can take effect.
                ignored_stops = ("tolfunhist",)
                if resumed and resume_sigma is not None:
                    ignored_stops += ("tolflatfitness",)
                stops = strategy.stop(ignore_list=ignored_stops)
                if stops:
                    stop_reason = "cma_stop: " + ", ".join(sorted(stops))
                    break
                sigma_used = float(strategy.sigma)
                samples = session.pending_samples
                if samples is None:
                    samples = strategy.ask()
                samples = list(samples)
                samples[-1] = session.best.vector.copy()
                session.pending_samples = samples
                candidates = [self.genome.repair(sample) for sample in samples]
                candidate_keys = [vector_key(candidate) for candidate in candidates]
                new_keys = {key for key in candidate_keys if key not in scorer.cache}
                if scorer.evaluations + len(new_keys) > evaluation_limit:
                    stop_reason = "evaluation_budget"
                    break
                scores = self._evaluate_population(candidates, selected_notes, executor)
                strategy.tell(samples, [score.cost for score in scores])
                session.pending_samples = None
                session.best = min([session.best, *scores], key=lambda score: score.cost)
                session.generations += 1
                session.best, passes, evaluations = self._refine(
                    session.best, selected_notes, executor,
                    refinement_passes, evaluation_limit,
                )
                local_passes += passes
                local_evaluations += evaluations
                completed = generation
                unique = scorer.evaluations - evaluations_before
                row = {
                    "generation": generation, "best_cost": session.best.cost,
                    "unique_candidates_scored": unique,
                    "total_generation": session.generations,
                    "total_unique_candidates_scored": scorer.evaluations,
                    "local_refinement_passes_completed": passes,
                    "local_refinement_evaluations": evaluations,
                    "duplicate_candidates": len(candidates) - len(set(candidate_keys)),
                }
                if diagnostics:
                    costs = np.asarray([score.cost for score in scores], dtype=float)
                    row.update({
                        "sigma_used": sigma_used, "sigma_next": float(strategy.sigma),
                        "population_cost_min": float(np.min(costs)),
                        "population_cost_median": float(np.median(costs)),
                        "population_cost_max": float(np.max(costs)),
                        "new_unique_candidates": len(new_keys),
                    })
                history.append(row)
                if progress_callback is not None:
                    progress_callback(generation, session.best.cost, unique)
                if diagnostics_callback is not None:
                    diagnostics_callback(CMAGenerationProgress(
                        generation=generation, total_generation=session.generations,
                        best_cost=session.best.cost, unique_candidates_scored=unique,
                        total_unique_candidates_scored=scorer.evaluations,
                        local_refinement_passes_completed=passes,
                        local_refinement_evaluations=evaluations,
                        sigma_used=sigma_used,
                        population_cost_min=row["population_cost_min"],
                        population_cost_median=row["population_cost_median"],
                        population_cost_max=row["population_cost_max"],
                    ))
                if scorer.evaluations >= evaluation_limit:
                    stop_reason = "evaluation_budget"
                    break

            # One final grid-neighbor polish pass on the best vector.
            session.best, polish_passes, polish_evaluations = self._refine(
                session.best, selected_notes, executor, 1, float("inf")
            )
            local_passes += polish_passes
            local_evaluations += polish_evaluations

        best = session.best
        decoded = self.genome.decode(best.vector)
        root = best.errors.get("Degree_1")
        result = CMAOptimizationResult(
            bore=decoded.bore, layout=decoded.layout, vector=best.vector.copy(),
            parameters=dict(zip(PARAMETER_NAMES, self.genome.physical(best.vector).tolist())),
            x_split_m=decoded.x_split_m,
            initial_cost=baseline.cost, final_cost=best.cost,
            initial_pitch_cost=baseline.pitch_cost, final_pitch_cost=best.pitch_cost,
            initial_q_reward=baseline.q_reward, final_q_reward=best.q_reward,
            initial_d_out_penalty=baseline.d_out_penalty, final_d_out_penalty=best.d_out_penalty,
            initial_geometry_penalty=baseline.geometry_penalty,
            final_geometry_penalty=best.geometry_penalty,
            initial_cent_errors=baseline.errors, cent_errors=best.errors,
            initial_relative_cent_errors=baseline.relative_errors,
            relative_cent_errors=best.relative_errors,
            initial_q_factors=baseline.q_factors, q_factors=best.q_factors,
            root_tuning_satisfied=None if root is None else abs(root) <= ROOT_TUNING_TOLERANCE_CENTS,
            generations=completed, evaluations=scorer.evaluations - evaluations_before,
            local_refinement_passes_completed=local_passes,
            local_refinement_evaluations=local_evaluations, stop_reason=stop_reason,
            resumed=resumed, total_generations=session.generations,
            total_evaluations=scorer.evaluations,
            resume_sigma_requested=resume_sigma, resume_sigma_applied=resume_sigma_applied,
            resume_sigma_pending=session.pending_resume_sigma,
        )
        if self.config.logbook_directory is not None:
            result.logbook_path = _write_run_log(
                Path(self.config.logbook_directory),
                self._log_payload(
                    result, decoded, selected_notes, history, started_at,
                    perf_counter() - started, start_cost, generations_before, evaluations_before,
                    refinement_passes,
                ),
            )
        return result

    def _log_payload(
        self, result: CMAOptimizationResult, decoded, notes, history, started_at,
        elapsed, start_cost, generations_before, evaluations_before, refinement_passes,
    ) -> dict[str, Any]:
        result_data = asdict(result)
        del result_data["logbook_path"], result_data["bore"], result_data["layout"]
        return {
            "schema_version": 5, "algorithm": "cma-es",
            "genome": "simplified_3_segment_conical_tonehole_22",
            "started_at_utc": started_at.isoformat(), "elapsed_seconds": elapsed,
            "config": asdict(self.config), "notes": notes,
            "local_refinement_passes_per_generation": refinement_passes,
            "seed_vector": self.seed_vector, "generation_history": history,
            "search_start_cost": start_cost, "resumed": result.resumed,
            "generations_before": generations_before,
            "evaluations_before": evaluations_before,
            "x_split_m": decoded.x_split_m,
            "d_out_penalty": decoded.d_out_penalty,
            "geometry_penalty": decoded.geometry_penalty,
            "bore_nodes": [list(point) for point in decoded.bore.segments],
            "holes": [
                {
                    "label": hole.label, "x_m": hole.position_m, "r_outer_m": hole.r_outer_m,
                    "r_inner_m": hole.r_inner_m, "wall_thickness_m": hole.wall_thickness_m,
                }
                for hole in decoded.layout.holes
            ],
            "result": result_data,
        }
