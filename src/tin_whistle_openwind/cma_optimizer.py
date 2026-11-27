"""Scalar CMA-ES refinement of whistle geometry."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

import cma
import numpy as np

from .genetic_optimizer import (
    GeneticAlgorithmConfig,
    GeneticGeometryOptimizer,
    GeometryDNA,
    _CandidateScore,
    _initialize_worker,
    _write_run_log,
)
from .genetic_winners import WinnerArchive
from .geometry import DEFAULT_DATA_DIR, DEFAULT_TEMPERATURE, MouthpieceGeometry, TaperedBoreGeometry
from .keys import WhistleKeyConfig
from .optimizer import ROOT_TUNING_TOLERANCE_CENTS, ToneholeLayout
from .tuning import DEGREE_LABELS, SECOND_REGISTER_FINGERINGS, TuningProfile


@dataclass(frozen=True)
class CMAAlgorithmConfig:
    """Controls scalar CMA-ES and optional normalized-coordinate local refinement."""

    population_size: int = 20
    generations: int = 100
    max_evaluations: int = 3000
    sigma: float = 1.0
    random_seed: int | None = None
    bore_radius_variation_fraction: float = 0.20
    include_second_register: bool = True
    optimize_endhole: bool = True
    optimize_bevel: bool | None = None
    independent_hole_geometry: bool | None = None
    max_outer_diameter_m: float = 0.018
    minimum_wall_m: float = 0.0009
    q_reward_weight: float = 1.0
    q_reward_scale: float = 40.0
    workers: int | None = None
    local_refinement_passes: int = 3
    logbook_directory: Path | str | None = None
    winner_directory: Path | str | None = DEFAULT_DATA_DIR / "cma-winners"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_evaluations, int)
            or isinstance(self.max_evaluations, bool)
            or self.max_evaluations < 1
        ):
            raise ValueError("max_evaluations must be a positive integer.")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive.")
        self._geometry_config()

    def _geometry_config(self) -> GeneticAlgorithmConfig:
        return GeneticAlgorithmConfig(
            population_size=self.population_size,
            generations=self.generations,
            elite_count=1,
            random_seed=self.random_seed,
            bore_radius_variation_fraction=self.bore_radius_variation_fraction,
            retune_closed_root=False,
            root_relative_q=True,
            include_second_register=self.include_second_register,
            optimize_endhole=self.optimize_endhole,
            optimize_bevel=self.optimize_bevel,
            independent_hole_geometry=self.independent_hole_geometry,
            max_outer_diameter_m=self.max_outer_diameter_m,
            minimum_wall_m=self.minimum_wall_m,
            q_reward_weight=self.q_reward_weight,
            q_reward_scale=self.q_reward_scale,
            workers=self.workers,
            winner_directory=self.winner_directory,
            logbook_directory=self.logbook_directory,
            local_refinement_passes=self.local_refinement_passes,
        )


@dataclass
class CMAOptimizationResult:
    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    dna: GeometryDNA
    initial_cost: float
    final_cost: float
    initial_pitch_cost: float | None
    final_pitch_cost: float | None
    initial_q_reward: float
    final_q_reward: float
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
    winner_archive_path: Path | None = None
    archive_candidates_loaded: int = 0
    warm_start_used: bool = False

    @property
    def improved(self) -> bool:
        return self.final_cost < self.initial_cost - 1e-6


class CMAGeometryOptimizer:
    """Minimize root-relative pitch/Q cost over normalized, penalized geometry."""

    def __init__(
        self,
        key_config: WhistleKeyConfig,
        tuning: TuningProfile,
        bore: TaperedBoreGeometry,
        layout: ToneholeLayout,
        temperature: float = DEFAULT_TEMPERATURE,
        mouthpiece: MouthpieceGeometry | None = None,
        config: CMAAlgorithmConfig | None = None,
    ) -> None:
        self.config = config or CMAAlgorithmConfig()
        self._scorer = GeneticGeometryOptimizer(
            key_config, tuning, bore, layout, temperature, mouthpiece,
            self.config._geometry_config(),
        )
        self.codec = self._scorer.codec

    def _coordinates(self, seed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        active = np.ones(len(seed), dtype=bool)
        if self.config.bore_radius_variation_fraction == 0:
            active[7:13] = False
            if self.config.optimize_endhole:
                active[-1] = False
        units = np.ones(len(seed))
        stds = np.ones(len(seed))
        stds[self.codec.radius_indices()] = self.codec.radius_search_scales()
        return np.flatnonzero(active), units, stds[active]

    def _refine(
        self, best: _CandidateScore, notes: tuple[str, ...],
        executor: ProcessPoolExecutor | None,
    ) -> tuple[_CandidateScore, int, int]:
        scorer = self._scorer
        before = scorer._evaluations
        passes = 0
        for _ in range(self.config.local_refinement_passes):
            neighbors = scorer._local_neighbors(best.vector)
            remaining = self.config.max_evaluations - scorer._evaluations
            selected = []
            seen = set()
            for neighbor in neighbors:
                key = scorer._individual_key(neighbor)
                if key in seen:
                    continue
                if key not in scorer._cache:
                    if remaining <= 0:
                        continue
                    remaining -= 1
                selected.append(neighbor)
                seen.add(key)
            if not selected:
                break
            passes += 1
            scores = scorer._evaluate_population(selected, notes, executor)
            candidate = min(scores, key=lambda score: score.cost)
            if candidate.cost >= best.cost:
                break
            best = candidate
        return best, passes, scorer._evaluations - before

    def optimize(
        self,
        notes: Sequence[str] | None = None,
        progress_callback: Callable[[int, float, int], None] | None = None,
    ) -> CMAOptimizationResult:
        available = list(DEGREE_LABELS)
        if self.config.include_second_register:
            available.extend(note for note in SECOND_REGISTER_FINGERINGS if note not in available)
        selected_notes = tuple(available if notes is None else notes)
        if not selected_notes or len(set(selected_notes)) != len(selected_notes):
            raise ValueError("At least one distinct tuning note is required.")
        unknown = set(selected_notes) - set(available)
        if unknown:
            raise ValueError(f"Unknown tuning notes: {sorted(unknown)}.")

        started_at = datetime.now(timezone.utc)
        started = perf_counter()
        scorer = self._scorer
        scorer._cache.clear()
        scorer._evaluations = 0
        seed = self.codec.from_geometry()
        baseline = scorer._evaluate(seed, selected_notes)
        best = baseline
        archive = None
        saved = []
        if self.config.winner_directory is not None:
            context = scorer._archive_context(selected_notes)
            context["selection_mode"] = "cma-es"
            archive = WinnerArchive(Path(self.config.winner_directory), context)
            saved = archive.load()
            if any(len(genome) != len(seed) for genome in saved):
                raise ValueError(f"Invalid genome length in CMA winner archive: {archive.path}")

        loaded = []
        for genome in saved:
            candidate = self.codec.repair(np.asarray(genome, dtype=float))
            key = scorer._individual_key(candidate)
            if key not in scorer._cache and scorer._evaluations >= self.config.max_evaluations:
                continue
            score = scorer._evaluate(candidate, selected_notes)
            loaded.append(score)
            if score.cost < best.cost:
                best = score
        warm_start_used = best.cost < baseline.cost
        start = best.vector.copy()
        start_cost = best.cost
        indices, units, stds = self._coordinates(seed)
        bounded = np.isin(indices, self.codec.radius_indices())
        lower = np.where(bounded, 0.0, -np.inf)
        upper = np.where(bounded, 1.0, np.inf)
        rng = np.random.default_rng(self.config.random_seed)
        strategy = cma.CMAEvolutionStrategy(
            start[indices], self.config.sigma,
            {
                "popsize": self.config.population_size,
                "CMA_stds": stds,
                "bounds": [lower, upper],
                "randn": lambda *shape: rng.standard_normal(shape),
                "seed": np.nan,
                "verbose": -9,
                "verb_log": 0,
            },
        )
        history = []
        local_passes = local_evaluations = 0
        completed = 0
        stop_reason = "generation_limit"
        with ExitStack() as stack:
            executor = None
            workers = scorer._worker_count()
            if workers > 1:
                executor = stack.enter_context(ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_initialize_worker,
                    initargs=(
                        scorer.key_config, scorer.tuning, self.codec.seed_bore,
                        self.codec.seed_layout, scorer.temperature, scorer.mouthpiece,
                        scorer.config,
                    ),
                ))
            for generation in range(1, self.config.generations + 1):
                stops = strategy.stop()
                if stops:
                    stop_reason = "cma_stop: " + ", ".join(sorted(stops))
                    break
                if self.config.logbook_directory is not None:
                    sigma_used = float(strategy.sigma)
                    coordinate_stds = np.asarray(strategy.stds, dtype=float).copy()
                samples = strategy.ask()
                candidates = []
                new_keys = set()
                candidate_keys = []
                for sample in samples:
                    candidate = start.copy()
                    candidate[indices] = sample
                    candidate = self.codec.repair(candidate)
                    candidates.append(candidate)
                    key = scorer._individual_key(candidate)
                    candidate_keys.append(key)
                    if key not in scorer._cache:
                        new_keys.add(key)
                if scorer._evaluations + len(new_keys) > self.config.max_evaluations:
                    stop_reason = "evaluation_budget"
                    break
                scores = scorer._evaluate_population(candidates, selected_notes, executor)
                strategy.tell(samples, [score.cost for score in scores])
                best = min([best, *scores], key=lambda score: score.cost)
                best, passes, evaluations = self._refine(best, selected_notes, executor)
                local_passes += passes
                local_evaluations += evaluations
                completed = generation
                row = {
                    "generation": generation, "best_cost": best.cost,
                    "unique_candidates_scored": scorer._evaluations,
                    "local_refinement_passes_completed": passes,
                    "local_refinement_evaluations": evaluations,
                    "duplicate_candidates": len(candidates) - len(set(candidate_keys)),
                }
                if self.config.logbook_directory is not None:
                    costs = np.asarray([score.cost for score in scores], dtype=float)
                    row.update({
                        "sigma_used": sigma_used,
                        "sigma_next": float(strategy.sigma),
                        "coordinate_std_min": float(np.min(coordinate_stds)),
                        "coordinate_std_median": float(np.median(coordinate_stds)),
                        "coordinate_std_max": float(np.max(coordinate_stds)),
                        "population_cost_min": float(np.min(costs)),
                        "population_cost_median": float(np.median(costs)),
                        "population_cost_max": float(np.max(costs)),
                        "new_unique_candidates": len(new_keys),
                        "previously_cached_candidates": sum(
                            key not in new_keys for key in candidate_keys
                        ),
                    })
                history.append(row)
                if progress_callback is not None:
                    progress_callback(generation, best.cost, scorer._evaluations)
                if scorer._evaluations >= self.config.max_evaluations:
                    stop_reason = "evaluation_budget"
                    break

        if archive is not None:
            archive.merge([
                (scorer._individual_key(score.vector), (0.0, score.cost))
                for score in scorer._cache.values()
            ])

        bore, layout = self.codec.decode(best.vector)
        root = best.errors.get("Degree_1")
        result = CMAOptimizationResult(
            bore=bore, layout=layout, dna=self.codec.physical_dna(best.vector),
            initial_cost=baseline.cost, final_cost=best.cost,
            initial_pitch_cost=baseline.pitch_cost, final_pitch_cost=best.pitch_cost,
            initial_q_reward=baseline.q_reward, final_q_reward=best.q_reward,
            initial_geometry_penalty=baseline.geometry_penalty,
            final_geometry_penalty=best.geometry_penalty,
            initial_cent_errors=baseline.errors, cent_errors=best.errors,
            initial_relative_cent_errors=baseline.relative_errors,
            relative_cent_errors=best.relative_errors,
            initial_q_factors=baseline.q_factors, q_factors=best.q_factors,
            root_tuning_satisfied=None if root is None else abs(root) <= ROOT_TUNING_TOLERANCE_CENTS,
            generations=completed, evaluations=scorer._evaluations,
            local_refinement_passes_completed=local_passes,
            local_refinement_evaluations=local_evaluations, stop_reason=stop_reason,
            winner_archive_path=archive.path if archive is not None else None,
            archive_candidates_loaded=len(loaded), warm_start_used=warm_start_used,
        )
        if self.config.logbook_directory is not None:
            result_data = asdict(result)
            del result_data["logbook_path"]
            result.logbook_path = _write_run_log(Path(self.config.logbook_directory), {
                "schema_version": 3, "algorithm": "cma-es",
                "genome_representation": "bounded_radius_seed_centered_normalized",
                "started_at_utc": started_at.isoformat(),
                "elapsed_seconds": perf_counter() - started,
                "config": asdict(self.config), "notes": selected_notes,
                "seed_genome": seed, "generation_history": history,
                "search_start_cost": start_cost,
                "archive": {
                    "path": archive.path if archive is not None else None,
                    "context": archive.context if archive is not None else None,
                    "loaded_genomes": [score.vector for score in loaded],
                },
                "result": result_data,
            })
        return result
