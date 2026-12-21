"""Generation-checkpointed, single-winner CMA optimization for case folders."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import platform
import signal
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cma
import numpy as np

from . import cma_optimizer as optimizer_module
from .case import load_case
from .cma_optimizer import (
    BIPOPGeometryOptimizer, _evaluate_worker, _initialize_worker, _record_from_score,
)
from .genome import snap_geometry_to_grid
from .keys import SUPPORTED_KEYS
from .pipeline import FinalWhistleDesign


def _atomic_bytes(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _write_json(path: Path, data: Any) -> None:
    _atomic_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def _identity(path: Path) -> dict[str, Any]:
    source_directory = Path(__file__).parent
    return {
        "case": hashlib.sha256((path / "case.json").read_bytes()).hexdigest(),
        "seed": hashlib.sha256((path / "seed.json").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cma": cma.__version__,
        "scipy": version("scipy"),
        "openwind": version("openwind"),
        "source": {
            source.name: hashlib.sha256(source.read_bytes()).hexdigest()
            for source in sorted(source_directory.glob("*.py"))
        },
    }


def _evaluate_case_worker(vector: np.ndarray) -> Any:
    try:
        return _evaluate_worker(vector)
    finally:
        if optimizer_module._worker_scorer is not None:
            optimizer_module._worker_scorer.cache.clear()


def _options(config: Any, population: int, maxiter: float = float("inf")) -> dict[str, Any]:
    return {
        "bounds": [0.0, 1.0], "popsize": population,
        "verbose": -9, "verb_log": 0, "verb_disp": 0,
        "tolx": config.tolx, "tolfun": config.tolfun,
        "tolfunhist": config.tolfunhist, "tolflatfitness": config.tolflatfitness,
        "tolstagnation": config.tolstagnation, "tolxstagnation": False,
        "maxiter": maxiter, "seed": np.nan,
    }


def _new_strategy(state: dict[str, Any], config: Any) -> None:
    run = state["restart"]
    sigma = config.sigma0
    population = state["base_population"]
    maxiter = float("inf")
    run_type = "small"
    if run and config.bipop and state["small_evals"] < max(1, state["large_evals"]):
        state["small_restarts"] += 1
        sigma *= 0.01 ** np.random.uniform()
        multiplier = 2 ** (run - state["small_restarts"])
        population = int(population * multiplier ** np.random.uniform() ** 2)
        maxiter = 0.5 * state["large_evals"] / population
    elif run:
        run_type = "large"
        population *= 2 ** (run - state["small_restarts"])
    center = (state["seed_vector"] if run == 0 else
              state["center_rng"].uniform(0.1, 0.9, len(state["seed_vector"])))
    state["strategy"] = cma.CMAEvolutionStrategy(center, sigma, _options(config, population, maxiter))
    state["run_type"] = run_type
    state["run_evals"] = 0


def _commit(path: Path, state: dict[str, Any], row: dict[str, Any] | None) -> None:
    if row is not None:
        with (path / "generations.jsonl").open("ab") as handle:
            handle.write((json.dumps(row, allow_nan=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
            state["log_offset"] = handle.tell()
    state["numpy_rng"] = np.random.get_state()
    _atomic_bytes(path / "checkpoint.pkl", pickle.dumps(state))


def run_case(directory: Path | str, *, resume: bool = False) -> dict[str, Any]:
    """Run or resume a case. Only load checkpoints from trusted case folders."""
    path = Path(directory)
    case = load_case(path)
    identity = _identity(path)
    optimizer = BIPOPGeometryOptimizer(
        SUPPORTED_KEYS[case.key_name], case.tuning, case.mouthpiece,
        case.config, case.temperature,
    )
    notes = optimizer._selected_notes(case.notes)
    checkpoint = path / "checkpoint.pkl"
    with (path / ".lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this case.") from exc
        if (path / "result.json").exists():
            raise FileExistsError("This case already has a final result.")
        if resume:
            if not checkpoint.exists():
                raise FileNotFoundError("No checkpoint exists for this case.")
            with checkpoint.open("rb") as handle:
                state = pickle.load(handle)
            if state["identity"] != identity:
                raise ValueError("Case inputs or runtime versions differ from the checkpoint.")
            np.random.set_state(state["numpy_rng"])
            state["strategy"].opts["randn"] = np.random.randn
            state["strategy"].sm.randn = np.random.randn
            log_path = path / "generations.jsonl"
            if not log_path.exists() or log_path.stat().st_size < state["log_offset"]:
                raise ValueError("Generation log is missing or shorter than the checkpoint.")
            with log_path.open("a+b") as handle:
                handle.truncate(state["log_offset"])
        else:
            if checkpoint.exists() or (path / "generations.jsonl").exists():
                raise FileExistsError("Case has existing progress; use --resume.")
            seed_vector = optimizer.genome.from_geometry(case.bore, case.holes)
            np.random.seed(case.config.random_seed)
            population = case.config.population_size or int(4 + 3 * np.log(len(seed_vector)))
            state = {
                "identity": identity, "seed_vector": seed_vector,
                "center_rng": np.random.default_rng(case.config.random_seed),
                "base_population": population, "restart": 0, "small_restarts": 0,
                "small_evals": 0, "large_evals": 0, "generation": 0,
                "evaluations": 0, "invalid": 0, "best": None, "initial": None,
                "log_offset": 0,
            }
            (path / "generations.jsonl").touch(exist_ok=False)
            _new_strategy(state, case.config)
            _commit(path, state, None)

        _write_json(path / "status.json", {"state": "running", "generation": state["generation"]})
        previous_handler = signal.getsignal(signal.SIGTERM)
        def terminate(_signal: int, _frame: Any) -> None:
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        try:
            with ProcessPoolExecutor(
                max_workers=case.config.workers, initializer=_initialize_worker,
                initargs=(optimizer.scorer, notes),
            ) as executor:
                if state["initial"] is None:
                    score, error = next(executor.map(_evaluate_case_worker, [state["seed_vector"]]))
                    state["evaluations"] += 1
                    if score is None:
                        raise RuntimeError(f"Seed evaluation failed: {error}")
                    state["initial"] = _record_from_score(state["seed_vector"], score, optimizer.genome.parameters_from_genome(state["seed_vector"]))
                    state["best"] = state["initial"]
                    _commit(path, state, None)
                stop_reason = "global_evaluation_budget"
                while True:
                    strategy = state["strategy"]
                    if strategy.stop():
                        state[state["run_type"] + "_evals"] += state["run_evals"]
                        if state["restart"] - state["small_restarts"] >= case.config.restarts:
                            stop_reason = "restart_limit"
                            break
                        state["restart"] += 1
                        _new_strategy(state, case.config)
                        strategy = state["strategy"]
                    population = strategy.popsize
                    if case.config.max_evaluations - state["evaluations"] < population:
                        break
                    vectors = list(strategy.ask())
                    accepted: list[Any] = []
                    costs: list[float] = []
                    pending = vectors
                    while pending:
                        outcomes = list(executor.map(_evaluate_case_worker, pending))
                        state["evaluations"] += len(pending)
                        state["run_evals"] += len(pending)
                        for vector, (score, error) in zip(pending, outcomes):
                            if score is None:
                                state["invalid"] += 1
                                continue
                            accepted.append(vector)
                            costs.append(score.cost)
                            if state["best"] is None or score.cost < state["best"]["total_cost"]:
                                state["best"] = _record_from_score(vector, score, optimizer.genome.parameters_from_genome(vector))
                        missing = population - len(accepted)
                        if not missing:
                            break
                        if case.config.max_evaluations - state["evaluations"] < missing:
                            pending = []
                            break
                        pending = list(strategy.ask(missing))
                    if len(accepted) != population:
                        break
                    strategy.tell(accepted, costs)
                    state["generation"] += 1
                    row = {
                        "generation": state["generation"], "restart": state["restart"],
                        "population": population, "evaluations": state["evaluations"],
                        "invalid": state["invalid"], "sigma": float(strategy.sigma),
                        "mean_cost": float(np.mean(costs)), "best": state["best"],
                    }
                    _commit(path, state, row)
                    print(f"generation={state['generation']} evaluations={state['evaluations']} best={state['best']['total_cost']:.6f}", flush=True)
            best = state["best"]
            parameters = optimizer.genome.parameters_from_genome(np.asarray(best["vector"]))
            snapped = snap_geometry_to_grid(parameters, optimizer.genome)
            score = optimizer.scorer.score_parameters(snapped, notes)
            snapped_record = _record_from_score(optimizer.genome.encode_genome(snapped), score, snapped)
            geometry = optimizer.genome.geometry_from_parameters(snapped)
            design = FinalWhistleDesign(case.key_name, case.tuning.name, geometry.bore, geometry.layout, {"mouthpiece_name": case.mouthpiece.name}).to_dict()
            result = {"initial": state["initial"], "continuous_best": best,
                      "snapped": snapped_record, "design": design,
                      "evaluations": state["evaluations"], "invalid": state["invalid"],
                      "generations": state["generation"], "stop_reason": stop_reason}
            _write_json(path / "result.json", result)
            _write_json(path / "status.json", {"state": "completed", "stop_reason": stop_reason, "generation": state["generation"]})
            return result
        except KeyboardInterrupt:
            _write_json(path / "status.json", {"state": "interrupted", "generation": state["generation"]})
            raise
        except Exception as exc:
            _write_json(path / "status.json", {"state": "failed", "generation": state["generation"], "error": str(exc)})
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)