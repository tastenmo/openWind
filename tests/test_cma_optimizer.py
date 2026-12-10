from __future__ import annotations

import numpy as np
import pytest

import tin_whistle_openwind.cma_optimizer as cma_module
from tin_whistle_openwind.cma_optimizer import (
    CMAAlgorithmConfig,
    CMAOptimizationResult,
    CMAGeometryOptimizer,
)
from tin_whistle_openwind.geometry import ConicalTonehole, TaperedBoreGeometry
from tin_whistle_openwind.genome import (
    LOWER, N_PARAMETERS, UPPER, SimplifiedBoreGenome,
)
from tin_whistle_openwind.keys import SUPPORTED_KEYS, pipe_length_m
from tin_whistle_openwind.optimizer import ToneholeLayout
from tin_whistle_openwind.scoring import CandidateScore
from tin_whistle_openwind.tuning import IRISH_FOLK_HYBRID

KEY = SUPPORTED_KEYS["Soprano_D"]


def make_genome() -> SimplifiedBoreGenome:
    return SimplifiedBoreGenome(
        r_mouthpiece_m=0.0065, r_min_m=0.004, l_endhole_m=0.020, wall_thickness_m=0.0027,
        min_hole_spacing_m=0.018, min_foot_clearance_m=0.030, target_max_d_out_m=0.006,
        d_out_penalty_weight=5.0,
    )


def test_genome_has_22_parameters():
    assert N_PARAMETERS == 22
    assert LOWER.shape == UPPER.shape == (22,)


def test_default_decode_is_non_widening_with_valid_holes():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    decoded = genome.decode(vector)
    radii = [r for _, r in decoded.bore.segments]
    assert len(radii) == 4
    assert radii[0] == pytest.approx(0.0065)
    assert all(a >= b for a, b in zip(radii, radii[1:]))
    assert min(radii) >= 0.004 - 1e-12
    holes = decoded.layout.holes
    assert len(holes) == 6
    for hole in holes:
        assert hole.r_inner_m >= hole.r_outer_m
        assert hole.wall_thickness_m == pytest.approx(0.0027)
        assert not hasattr(hole, "bevel_deg")
    positions = [h.position_m for h in holes]
    assert positions == sorted(positions)
    assert positions[2] < decoded.x_split_m < positions[3]


def test_seed_geometry_sets_fixed_wall_thickness():
    bore = TaperedBoreGeometry.cylindrical("seed", 0.0065, 0.221)
    layout = ToneholeLayout([
        ConicalTonehole("L1", 0.080, 0.0028, 0.0033, 0.0022),
        ConicalTonehole("L2", 0.100, 0.0028, 0.0033, 0.0022),
        ConicalTonehole("L3", 0.120, 0.0028, 0.0033, 0.0022),
        ConicalTonehole("R1", 0.140, 0.0028, 0.0033, 0.0022),
        ConicalTonehole("R2", 0.160, 0.0028, 0.0033, 0.0022),
        ConicalTonehole("R3", 0.180, 0.0028, 0.0033, 0.0022),
    ])
    optimizer = CMAGeometryOptimizer(
        KEY,
        IRISH_FOLK_HYBRID,
        config=CMAAlgorithmConfig(wall_thickness_m=0.0027),
    )

    optimizer.seed_from_geometry(bore, layout)

    assert optimizer.config.wall_thickness_m == pytest.approx(0.0022)
    decoded = optimizer.genome.decode(optimizer.seed_vector)
    assert all(
        hole.wall_thickness_m == pytest.approx(0.0022)
        for hole in decoded.layout.holes
    )


def test_cost_reduction_decomposition_separates_pitch_q_and_penalties():
    result = object.__new__(CMAOptimizationResult)
    result.initial_cost = 100.0
    result.final_cost = 60.0
    result.initial_pitch_cost = 80.0
    result.final_pitch_cost = 50.0
    result.initial_q_reward = 1.0
    result.final_q_reward = 2.0
    result.initial_d_out_penalty = 21.0
    result.final_d_out_penalty = 12.0
    result.initial_geometry_penalty = 0.0
    result.final_geometry_penalty = 0.0

    assert result.cost_reduction == pytest.approx(40.0)
    assert result.pitch_cost_reduction == pytest.approx(30.0)
    assert result.q_reward_increase == pytest.approx(1.0)
    assert result.penalty_reduction == pytest.approx(9.0)
    assert sum(result.cost_reduction_decomposition.values()) == pytest.approx(40.0)


def test_decode_enforces_four_millimeter_bore_radius_floor():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    vector[1:4] = 1.0

    decoded = genome.decode(vector)

    assert [radius for _, radius in decoded.bore.segments[1:]] == pytest.approx(
        [0.004, 0.004, 0.004]
    )


def test_decode_caps_inner_hole_diameter_at_eight_millimeters():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    vector[10:22] = 1.0

    decoded = genome.decode(vector)

    assert max(hole.r_inner_m for hole in decoded.layout.holes) == pytest.approx(0.004)
    assert all(hole.r_inner_m >= hole.r_outer_m for hole in decoded.layout.holes)


def test_repair_enforces_bounds_and_spacing():
    genome = make_genome()
    rng = np.random.default_rng(0)
    for _ in range(20):
        repaired = genome.repair(rng.random(N_PARAMETERS))
        assert np.all(repaired >= 0) and np.all(repaired <= 1)
        np.testing.assert_allclose(genome.repair(repaired), repaired)
        decoded = genome.decode(repaired)
        positions = [h.position_m for h in decoded.layout.holes]
        gaps = np.diff(positions)
        assert np.all(gaps >= 0.001 - 1e-9)


def test_d_out_penalty_is_soft_and_quadratic():
    genome = make_genome()
    assert genome.d_out_penalty(np.full(6, 0.003)) == 0.0
    small = genome.d_out_penalty(np.full(6, 0.0035))
    large = genome.d_out_penalty(np.full(6, 0.004))
    assert 0 < small < large


def test_encode_decode_round_trip():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    decoded = genome.decode(vector)
    again = genome.from_geometry(decoded.bore, decoded.layout)
    np.testing.assert_allclose(again, genome.repair(again))
    redecoded = genome.decode(again)
    assert [h.position_m for h in redecoded.layout.holes] == pytest.approx(
        [h.position_m for h in decoded.layout.holes], abs=1e-3
    )


class FakeScorer:
    def __init__(self, genome):
        self.genome = genome
        self.cache = {}
        self.evaluations = 0
        self.key_config = KEY
        self.tuning = IRISH_FOLK_HYBRID
        self.mouthpiece = None
        self.temperature = 20.0

    def score(self, vector, notes):
        cost = float(np.sum((vector - 0.5) ** 2))
        return CandidateScore(vector.copy(), cost, cost, 0.0, 0.0, 0.0, {"Degree_1": 0.0})

    def evaluate(self, vector, notes):
        vector = self.genome.repair(vector)
        key = cma_module.vector_key(vector)
        if key not in self.cache:
            self.cache[key] = self.score(vector, notes)
            self.evaluations += 1
        return self.cache[key]


def run_fake(monkeypatch, **overrides):
    config = CMAAlgorithmConfig(
        population_size=6, generations=5, max_evaluations=1000, workers=1,
        random_seed=3, include_second_register=False, **overrides,
    )
    optimizer = CMAGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    monkeypatch.setattr(optimizer, "_scorer", FakeScorer(optimizer.genome))
    return optimizer.optimize(notes=["Degree_1"])


def test_cma_is_reproducible_and_improves(monkeypatch):
    first = run_fake(monkeypatch)
    second = run_fake(monkeypatch)
    np.testing.assert_array_equal(first.vector, second.vector)
    assert first.final_cost <= first.initial_cost
    assert len(first.vector) == 22


def test_each_generation_includes_previous_best(monkeypatch):
    class RecordingStrategy:
        def __init__(self, _mean, sigma, options):
            self.sigma = sigma
            self.population_size = options["popsize"]
            self.rng = np.random.default_rng(10)
            self.populations = []
            self.stop_conditions_ignored = []

        def stop(self, ignore_list=()):
            self.stop_conditions_ignored.append(ignore_list)
            conditions = {"tolfunhist": "flat incumbent history"}
            return {key: value for key, value in conditions.items() if key not in ignore_list}

        def ask(self):
            return self.rng.random((self.population_size, N_PARAMETERS)).tolist()

        def tell(self, samples, _costs):
            self.populations.append([sample.copy() for sample in samples])

    config = CMAAlgorithmConfig(
        population_size=6, generations=4, max_evaluations=1000, workers=1,
        random_seed=3, include_second_register=False,
    )
    optimizer = CMAGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    scorer = FakeScorer(optimizer.genome)
    monkeypatch.setattr(optimizer, "_scorer", scorer)
    strategies = []

    def make_strategy(*args):
        strategy = RecordingStrategy(*args)
        strategies.append(strategy)
        return strategy

    monkeypatch.setattr(cma_module.cma, "CMAEvolutionStrategy", make_strategy)
    optimizer.optimize(notes=["Degree_1"])

    populations = strategies[0].populations
    assert len(populations) == config.generations
    assert strategies[0].stop_conditions_ignored == [("tolfunhist",)] * config.generations
    previous_best = optimizer.seed_vector
    for population in populations:
        assert len(population) == config.population_size
        np.testing.assert_allclose(population[-1], previous_best)
        previous_best = min(
            [scorer.evaluate(sample, ("Degree_1",)) for sample in population],
            key=lambda score: score.cost,
        ).vector


def test_resume_can_override_local_refinement_passes(monkeypatch):
    class RecordingStrategy:
        def __init__(self, _mean, sigma, options):
            self.sigma = sigma
            self.population_size = options["popsize"]
            self.rng = np.random.default_rng(10)
            self.stop_calls = []
            self.sigma_at_stop = []

        def stop(self, ignore_list=()):
            self.stop_calls.append(ignore_list)
            self.sigma_at_stop.append(self.sigma)
            if len(self.stop_calls) == 1:
                return {}
            conditions = {"tolflatfitness": "flat population"}
            return {key: value for key, value in conditions.items() if key not in ignore_list}

        def ask(self):
            return self.rng.random((self.population_size, N_PARAMETERS)).tolist()

        def tell(self, _samples, _costs):
            pass

    config = CMAAlgorithmConfig(
        population_size=6, generations=1, max_evaluations=1000, workers=1,
        random_seed=3, include_second_register=False, local_refinement_passes=0,
    )
    optimizer = CMAGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    monkeypatch.setattr(optimizer, "_scorer", FakeScorer(optimizer.genome))
    monkeypatch.setattr(cma_module.cma, "CMAEvolutionStrategy", RecordingStrategy)
    refinement_passes = []
    refine = optimizer._refine

    def record_refinement(best, notes, executor, passes, evaluation_limit):
        refinement_passes.append(passes)
        return refine(best, notes, executor, passes, evaluation_limit)

    monkeypatch.setattr(optimizer, "_refine", record_refinement)
    optimizer.optimize(notes=["Degree_1"])
    refinement_passes.clear()

    result = optimizer.optimize(
        notes=["Degree_1"], resume=True, resume_sigma=0.1, local_refinement_passes=2
    )

    assert result.resumed
    assert refinement_passes == [2, 1]
    assert optimizer._session is not None
    strategy = optimizer._session.strategy
    assert strategy.stop_calls == [("tolfunhist",), ("tolfunhist", "tolflatfitness")]
    assert strategy.sigma_at_stop == pytest.approx([config.sigma, 0.1])


def test_generation_progress_reports_local_refinement(monkeypatch):
    config = CMAAlgorithmConfig(
        population_size=6, generations=1, max_evaluations=1000, workers=1,
        random_seed=3, include_second_register=False, local_refinement_passes=1,
    )
    optimizer = CMAGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    monkeypatch.setattr(optimizer, "_scorer", FakeScorer(optimizer.genome))
    progress = []

    optimizer.optimize(notes=["Degree_1"], diagnostics_callback=progress.append)

    assert len(progress) == 1
    assert progress[0].local_refinement_passes_completed == 1
    assert progress[0].local_refinement_evaluations > 0


def test_pipeline_can_change_local_refinement_passes_when_resuming(monkeypatch):
    import tin_whistle_openwind.pipeline as pipeline_module
    from tin_whistle_openwind.pipeline import WhistleDesignPipeline

    class RecordingOptimizer:
        def __init__(self, *args, config, **kwargs):
            self.refinement_passes = []

        def seed_from_geometry(self, _bore, _layout):
            pass

        def optimize(self, **kwargs):
            self.refinement_passes.append(kwargs["local_refinement_passes"])
            return object()

    monkeypatch.setattr(pipeline_module, "CMAGeometryOptimizer", RecordingOptimizer)
    pipeline = WhistleDesignPipeline("Soprano_D", mouthpiece_name="MouthpieceDN16V2")
    genome = make_genome()
    decoded = genome.decode(genome.default_vector(pipe_length_m(KEY)))
    config = CMAAlgorithmConfig(
        population_size=6, generations=1, max_evaluations=100, workers=1,
        include_second_register=False, local_refinement_passes=0,
    )

    pipeline.run_cma_refinement(decoded.bore, decoded.layout, config=config)
    pipeline.run_cma_refinement(
        decoded.bore,
        decoded.layout,
        config=CMAAlgorithmConfig(
            population_size=6, generations=1, max_evaluations=100, workers=1,
            include_second_register=False, local_refinement_passes=1,
        ),
        resume=True,
        local_refinement_passes=1,
    )

    assert pipeline._cma_optimizer.refinement_passes == [0, 1]


def test_cma_respects_evaluation_budget(monkeypatch):
    config = CMAAlgorithmConfig(
        population_size=6, generations=50, max_evaluations=20, workers=1,
        random_seed=3, include_second_register=False,
    )
    optimizer = CMAGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    monkeypatch.setattr(optimizer, "_scorer", FakeScorer(optimizer.genome))
    result = optimizer.optimize(notes=["Degree_1"])
    assert result.stop_reason == "evaluation_budget"
    assert result.evaluations - result.local_refinement_evaluations <= 20 + 1


def test_logbook_is_written(monkeypatch, tmp_path):
    result = run_fake(monkeypatch, logbook_directory=tmp_path)
    import json
    data = json.loads(result.logbook_path.read_text())
    assert data["schema_version"] == 5
    assert data["local_refinement_passes_per_generation"] == 0
    assert "x_split_m" in data and "d_out_penalty" in data
    assert all("angle" not in key for hole in data["holes"] for key in hole)


def test_real_decoded_geometry_simulates():
    from tin_whistle_openwind.geometry import WhistleGeometryFactory
    from tin_whistle_openwind.scoring import GeometryScorer

    mouthpiece = WhistleGeometryFactory().load_mouthpiece("MouthpieceDN16V2")
    config = CMAAlgorithmConfig(include_second_register=False)
    scorer = GeometryScorer(KEY, IRISH_FOLK_HYBRID, mouthpiece, config, 20.0)
    vector = scorer.genome.default_vector(pipe_length_m(KEY))
    score = scorer.evaluate(vector, ("Degree_1",))
    assert score.cost < 1e6
    assert "Degree_1" in score.errors
