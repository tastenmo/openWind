from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tin_whistle_openwind import case_runner
from tin_whistle_openwind.case import create_case, load_case
from tin_whistle_openwind.cma_optimizer import CMAAlgorithmConfig
from tin_whistle_openwind.genome import SimplifiedBoreGenome
from tin_whistle_openwind.geometry import MouthpieceGeometry
from tin_whistle_openwind.keys import SUPPORTED_KEYS, pipe_length_m
from tin_whistle_openwind.scoring import CandidateScore, GeometryScorer
from tin_whistle_openwind.tuning import IRISH_FOLK_HYBRID


def fake_evaluate(vector):
    cost = float(np.sum((vector - 0.5) ** 2))
    return CandidateScore(
        vector=np.asarray(vector), cost=cost, pitch_cost=cost, q_reward=0,
        d_out_penalty=0, geometry_penalty=0,
        errors={"Degree_1": 0}, relative_errors={"Degree_1": 0},
        q_factors={"Degree_1": 40}, pitch_cost_oct1=cost, q_min=40,
    ), None


def make_case(path):
    genome = SimplifiedBoreGenome(wall_thickness_m=0.0022)
    geometry = genome.decode_genome(genome.default_vector(pipe_length_m(SUPPORTED_KEYS["Soprano_D"])))
    create_case(
        path, key_name="Soprano_D", tuning=IRISH_FOLK_HYBRID,
        mouthpiece=MouthpieceGeometry.load("MouthpieceDN16V5"),
        config=CMAAlgorithmConfig(max_evaluations=17, population_size=4, workers=1, random_seed=42),
        bore=geometry.bore, holes=geometry.layout, notes=("Degree_1",),
    )
    return geometry


def test_case_roundtrip_and_existing_case_protection(tmp_path):
    path = tmp_path / "case"
    geometry = make_case(path)
    case = load_case(path)
    assert case.bore == geometry.bore
    assert case.holes == geometry.layout
    assert case.notes == ("Degree_1",)
    with pytest.raises(FileExistsError):
        make_case(path)


def test_resume_preserves_generation_trajectory(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    interrupted = tmp_path / "interrupted"
    make_case(baseline)
    make_case(interrupted)
    monkeypatch.setattr(case_runner, "_evaluate_worker", fake_evaluate)
    monkeypatch.setattr(GeometryScorer, "score_parameters", lambda self, parameters, notes: fake_evaluate(self.genome.encode_genome(parameters))[0])
    expected = case_runner.run_case(baseline)
    original_commit = case_runner._commit

    def interrupt_after_generation(path, state, row):
        original_commit(path, state, row)
        if row and row["generation"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(case_runner, "_commit", interrupt_after_generation)
    with pytest.raises(KeyboardInterrupt):
        case_runner.run_case(interrupted)
    monkeypatch.setattr(case_runner, "_commit", original_commit)
    actual = case_runner.run_case(interrupted, resume=True)
    assert actual == expected
    assert (baseline / "generations.jsonl").read_text() == (interrupted / "generations.jsonl").read_text()
    assert json.loads((interrupted / "status.json").read_text())["state"] == "completed"
    with pytest.raises(FileExistsError):
        case_runner.run_case(interrupted, resume=True)


def test_restart_and_uncommitted_log_recovery(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    interrupted = tmp_path / "interrupted"
    make_case(baseline)
    make_case(interrupted)
    monkeypatch.setattr(case_runner, "_evaluate_worker", fake_evaluate)
    monkeypatch.setattr(GeometryScorer, "score_parameters", lambda self, parameters, notes: fake_evaluate(self.genome.encode_genome(parameters))[0])
    original_options = case_runner._options

    def short_runs(config, population, maxiter=float("inf")):
        return {**original_options(config, population, maxiter), "maxiter": 1}

    monkeypatch.setattr(case_runner, "_options", short_runs)
    expected = case_runner.run_case(baseline)
    rows = [json.loads(line) for line in (baseline / "generations.jsonl").read_text().splitlines()]
    assert len({row["restart"] for row in rows}) > 1
    original_atomic = case_runner._atomic_bytes
    failed = False

    def interrupted_write(path, data):
        nonlocal failed
        if path.name == "checkpoint.pkl" and not failed and (interrupted / "generations.jsonl").stat().st_size:
            failed = True
            raise OSError("simulated checkpoint failure")
        original_atomic(path, data)

    monkeypatch.setattr(case_runner, "_atomic_bytes", interrupted_write)
    with pytest.raises(OSError, match="simulated checkpoint failure"):
        case_runner.run_case(interrupted)
    monkeypatch.setattr(case_runner, "_atomic_bytes", original_atomic)
    actual = case_runner.run_case(interrupted, resume=True)
    assert actual == expected
    assert (baseline / "generations.jsonl").read_text() == (interrupted / "generations.jsonl").read_text()


def test_resume_rejects_changed_inputs(tmp_path, monkeypatch):
    path = tmp_path / "case"
    make_case(path)
    monkeypatch.setattr(case_runner, "_evaluate_worker", fake_evaluate)
    original_commit = case_runner._commit

    def interrupt(path, state, row):
        original_commit(path, state, row)
        if row:
            raise KeyboardInterrupt

    monkeypatch.setattr(case_runner, "_commit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        case_runner.run_case(path)
    with (path / "case.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="differ"):
        case_runner.run_case(path, resume=True)


def test_scorer_resolves_and_rewards_half_power_q_and_applies_outer_diameter_penalty(monkeypatch):
    config = CMAAlgorithmConfig(
        d_out_penalty_weight=5.0,
        target_max_d_out_m=0.006,
        q_reward_weight=5.0,
        q_reward_scale=45.0,
        openwind_points=1201,
    )
    key_config = SUPPORTED_KEYS["Soprano_D"]
    scorer = GeometryScorer(key_config, IRISH_FOLK_HYBRID, None, config)

    class SyntheticModel:
        def __init__(self, *args, **kwargs):
            pass

        def response(self, fingering, target_hz, **kwargs):
            frequencies = np.linspace(target_hz * 0.75, target_hz * 1.25, config.openwind_points)
            admittance = 100.0 / (1.0 + ((frequencies - target_hz) / 10.0) ** 2)
            return SimpleNamespace(
                frequencies_hz=frequencies,
                impedance=1.0 / admittance,
            )

    monkeypatch.setattr("tin_whistle_openwind.scoring.OpenWInDToneholeModel", SyntheticModel)
    vector = scorer.genome.default_vector(pipe_length_m(key_config))
    vector[10:16] = 1.0
    score = scorer.score(vector, ("Degree_1",))

    expected_penalty = 5.0 * 6 * (8.0 - 6.0) ** 2
    expected_q = key_config.root_freq_12tet_hz / (
        20.0 * np.sqrt(np.sqrt(2.0) - 1.0)
    )
    assert score.d_out_penalty == pytest.approx(expected_penalty)
    assert score.q_factors["Degree_1"] == pytest.approx(expected_q, rel=0.01)
    assert score.q_reward == pytest.approx(
        5.0 / (1.0 + 45.0 / score.q_factors["Degree_1"])
    )
    assert score.cost == pytest.approx(
        score.pitch_cost + score.d_out_penalty - score.q_reward
    )