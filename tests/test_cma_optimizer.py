from __future__ import annotations

import numpy as np
import pytest

import tin_whistle_openwind.cma_optimizer as cma_module
from tin_whistle_openwind.cma_optimizer import CMAAlgorithmConfig, CMAGeometryOptimizer
from tin_whistle_openwind.genome import (
    LOWER, N_PARAMETERS, UPPER, SimplifiedBoreGenome,
)
from tin_whistle_openwind.keys import SUPPORTED_KEYS, pipe_length_m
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
    assert decoded.x_split_m == round(0.5 * (positions[2] + positions[3]), 4)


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
