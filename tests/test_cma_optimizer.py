from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

import tin_whistle_openwind.scoring as scoring_module
from tin_whistle_openwind.cma_optimizer import (
    BIPOPGeometryOptimizer,
    CMAAlgorithmConfig,
    evaluate_whistle,
    extract_pareto_front,
    make_x0_sampler,
)
from tin_whistle_openwind.genome import (
    N_PARAMETERS,
    GenomeParameters,
    SimplifiedBoreGenome,
    decode_genome,
    encode_genome,
    snap_geometry_to_grid,
)
from tin_whistle_openwind.keys import SUPPORTED_KEYS, pipe_length_m
from tin_whistle_openwind.scoring import CandidateScore
from tin_whistle_openwind.optimizer import OpenWInDToneholeModel
from tin_whistle_openwind.resonances import resonance_peak_rows
from tin_whistle_openwind.tuning import (
    DEGREE_LABELS,
    IRISH_FOLK_HYBRID,
    SECOND_REGISTER_FINGERINGS,
)

KEY = SUPPORTED_KEYS["Soprano_D"]


def make_genome() -> SimplifiedBoreGenome:
    return SimplifiedBoreGenome(
        r_mouthpiece_m=0.0065,
        r_min_m=0.004,
        r_ceiling_m=0.0075,
        l_endhole_m=0.020,
        wall_thickness_m=0.0022,
        min_hole_spacing_m=0.018,
        min_foot_clearance_m=0.030,
    )


def make_seed(genome: SimplifiedBoreGenome):
    parameters = GenomeParameters(
        body_length_m=0.221,
        bore_radii_m=(0.0068, 0.0061, 0.0058),
        positions_m=(0.060, 0.085, 0.110, 0.111, 0.136, 0.161),
        r_outer_m=(0.0028,) * 6,
        r_inner_m=(0.0033,) * 6,
    )
    decoded = genome.geometry_from_parameters(parameters)
    return decoded.bore, decoded.layout


def test_openwind_sweep_resolution_benchmark():
    """A 601-point grid preserves the real seed resonance while reducing sweep cost."""
    bore, layout = make_seed(make_genome())
    model = OpenWInDToneholeModel(bore, layout)

    def measure(n_points):
        durations = []
        peaks = []
        q_factors = []
        for _ in range(3):
            started = time.perf_counter()
            response = model.response(
                "Degree_1", 587.0,
                f_min=440.25,
                f_max=733.75,
                n_points=n_points,
            )
            durations.append(time.perf_counter() - started)
            rows = resonance_peak_rows(response.frequencies_hz, response.impedance, "Y")
            row = min(rows, key=lambda item: abs(float(item["Peak (Hz)"]) - 587.0))
            peaks.append(float(row["Peak (Hz)"]))
            q_factors.append(float(row["Q"]))
        return float(np.median(durations)), float(np.median(peaks)), float(np.median(q_factors))

    # Warm OpenWind and library caches before measuring.
    measure(601)
    duration_1201, peak_1201, q_1201 = measure(1201)
    duration_601, peak_601, q_601 = measure(601)

    print(
        f"OpenWind benchmark: 1201={duration_1201:.4f}s, "
        f"601={duration_601:.4f}s, peak={peak_601:.3f}Hz, Q={q_601:.3f}"
    )
    assert abs(peak_601 - peak_1201) < 1.0
    assert abs(q_601 - q_1201) < 5.0
    assert duration_601 < duration_1201


def test_genome_is_22_normalized_parameters_and_supports_openwind_seed_roundtrip():
    genome = make_genome()
    bore, layout = make_seed(genome)

    encoded = encode_genome((bore, layout), genome)
    decoded = decode_genome(encoded, genome)

    assert encoded.shape == (N_PARAMETERS,)
    assert np.all((0.0 <= encoded) & (encoded <= 1.0))
    np.testing.assert_allclose(
        encode_genome(decoded, genome), encoded, rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        [hole.position_m for hole in decoded.layout.holes],
        [hole.position_m for hole in layout.holes],
        atol=1e-12,
    )
    assert len(decoded.parameters.bore_hole_radii_m) == 6
    assert len(decoded.parameters.wall_thicknesses_m) == 6
    assert len(decoded.layout.holes) == 6
    assert all(hole.wall_thickness_m == pytest.approx(0.0022) for hole in decoded.layout.holes)


def test_random_genomes_always_decode_to_valid_geometry():
    genome = make_genome()
    rng = np.random.default_rng(42)

    for vector in rng.uniform(0.0, 1.0, size=(1000, N_PARAMETERS)):
        parameters = genome.parameters_from_genome(vector)
        positions = np.asarray(parameters.positions_m)
        gaps = np.diff(positions)

        assert 0.004 <= min(parameters.bore_radii_m)
        assert max(parameters.bore_radii_m) <= 0.0075
        assert positions[0] >= 0.020
        assert positions[-1] <= parameters.body_length_m - 0.030
        assert np.all(gaps >= genome.gaps_m - 1e-12)
        assert np.all(np.asarray(parameters.r_outer_m) <= parameters.r_inner_m)
        assert max(parameters.r_inner_m) <= 0.004


def test_direct_bore_genes_allow_widening_and_hole_inner_genes_have_full_range():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    vector[1:4] = (1.0, 0.5, 0.0)
    vector[10:16] = 0.5
    vector[16:22] = 1.0

    decoded = genome.decode_genome(vector)

    assert decoded.parameters.bore_radii_m == pytest.approx((0.0075, 0.00575, 0.004))
    assert all(
        hole.r_inner_m == pytest.approx(0.004) for hole in decoded.layout.holes
    )


def test_hole_position_bore_radii_and_chimneys_are_independent():
    genome = make_genome()
    vector = genome.default_vector(pipe_length_m(KEY))
    vector[22:28] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    vector[28:34] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

    decoded = genome.decode_genome(vector)

    np.testing.assert_allclose(
        decoded.parameters.bore_hole_radii_m,
        np.linspace(0.0040, 0.0075, 6),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        decoded.parameters.wall_thicknesses_m,
        np.linspace(0.0015, 0.0035, 6),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [hole.wall_thickness_m for hole in decoded.layout.holes],
        np.linspace(0.0015, 0.0035, 6),
        atol=1e-12,
    )


def test_grid_snapping_preserves_constraints_and_uses_requested_resolutions():
    genome = make_genome()
    parameters = genome.parameters_from_genome(
        np.random.default_rng(7).uniform(0.05, 0.95, size=N_PARAMETERS)
    )

    snapped = snap_geometry_to_grid(parameters, genome)

    assert snapped.body_length_m * 10000 == pytest.approx(
        round(snapped.body_length_m * 10000)
    )
    assert np.asarray(snapped.bore_radii_m) * 10000 == pytest.approx(
        np.round(np.asarray(snapped.bore_radii_m) * 10000)
    )
    assert np.asarray(snapped.r_outer_m) * 20000 == pytest.approx(
        np.round(np.asarray(snapped.r_outer_m) * 20000)
    )
    assert np.all(np.diff(snapped.positions_m) >= genome.gaps_m - 1e-12)
    assert np.all(np.asarray(snapped.r_inner_m) >= snapped.r_outer_m)


def test_x0_sampler_uses_seed_once_then_random_restart_centers():
    seed = np.linspace(0.0, 1.0, N_PARAMETERS)
    sample = make_x0_sampler(seed, random_seed=3)

    np.testing.assert_array_equal(sample(), seed)
    restart = sample()
    assert restart.shape == (N_PARAMETERS,)
    assert np.all((restart >= 0.1) & (restart <= 0.9))


def test_pareto_front_uses_four_objectives_and_excludes_dominated_candidates():
    archive = [
        {
            "vector": [0.1],
            "pitch_cost_oct1": 1.0,
            "pitch_cost_oct2": 4.0,
            "q_reward": 2.0,
            "penalties": 3.0,
        },
        {
            "vector": [0.2],
            "pitch_cost_oct1": 2.0,
            "pitch_cost_oct2": 1.0,
            "q_reward": 3.0,
            "penalties": 1.0,
        },
        {
            "vector": [0.3],
            "pitch_cost_oct1": 2.0,
            "pitch_cost_oct2": 4.0,
            "q_reward": 1.0,
            "penalties": 4.0,
        },
    ]

    front = extract_pareto_front(archive)

    assert [candidate["vector"] for candidate in front] == [[0.1], [0.2]]


class FakeScorer:
    def __init__(self, genome: SimplifiedBoreGenome, *, fail: bool = False):
        self.genome = genome
        self.fail = fail

    def evaluate(self, vector, _notes):
        if self.fail:
            raise RuntimeError("simulated acoustic failure")
        vector = self.genome.repair(vector)
        params = self.genome.parameters_from_genome(vector)
        geometry = self.genome.geometry_from_parameters(params)
        pitch_oct1 = float(vector[0])
        pitch_oct2 = float(vector[1])
        q_reward = float(vector[2])
        cost = 0.6 * pitch_oct1 + 0.4 * pitch_oct2 - q_reward
        return CandidateScore(
            vector=vector.copy(),
            cost=cost,
            pitch_cost=0.6 * pitch_oct1 + 0.4 * pitch_oct2,
            q_reward=q_reward,
            d_out_penalty=geometry.d_out_penalty,
            geometry_penalty=geometry.geometry_penalty,
            errors={"Degree_1": float(vector[0])},
            relative_errors={"Degree_1": float(vector[0])},
            q_factors={"Degree_1": 10.0},
            pitch_cost_oct1=pitch_oct1,
            pitch_cost_oct2=pitch_oct2,
            q_min=10.0,
        )

    def score_parameters(self, parameters, _notes):
        vector = self.genome.encode_genome(parameters)
        return self.evaluate(vector, ("Degree_1",))


class ParallelScorer(FakeScorer):
    def evaluate(self, vector, notes):
        time.sleep(0.02)
        if vector[0] > 0.6:
            raise RuntimeError("test rejection")
        score = super().evaluate(vector, notes)
        score.q_min = float(os.getpid())
        return score


def test_objective_returns_nan_for_simulation_failures_without_archiving():
    genome = make_genome()
    archive = []

    cost = evaluate_whistle(
        genome.default_vector(pipe_length_m(KEY)),
        FakeScorer(genome, fail=True),
        ("Degree_1",),
        archive,
    )

    assert np.isnan(cost)
    assert archive == []


def test_scoring_preserves_separate_octave_costs_and_sixty_forty_scalar_split(monkeypatch):
    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def response(self, fingering, target, **_kwargs):
            cents = {"Degree_1": [0.0], "Degree_2": [10.0, 20.0], "Octave_Degree_1": [0.0]}[fingering]
            frequencies = np.asarray([target * (2.0 ** index) for index in range(len(cents))])
            return SimpleNamespace(
                frequencies_hz=frequencies,
                impedance=cents_to_complex(cents),
            )

    def cents_to_complex(cents):
        return np.asarray(cents, dtype=float).astype(complex)

    def broad_peaks(frequencies, impedance, _quantity):
        cents = impedance.real
        return [
            {
                "Peak (Hz)": float(frequency * 2.0 ** (float(error) / 1200.0)),
                "Q": 100.0,
            }
            for frequency, error in zip(frequencies, cents)
        ]

    monkeypatch.setattr(scoring_module, "OpenWInDToneholeModel", FakeModel)
    monkeypatch.setattr(scoring_module, "resonance_peak_rows", broad_peaks)
    config = CMAAlgorithmConfig(
        include_second_register=True,
        q_reward_weight=0.0,
    )
    scorer = scoring_module.GeometryScorer(KEY, IRISH_FOLK_HYBRID, None, config)
    vector = scorer.genome.default_vector(pipe_length_m(KEY))

    score = scorer.score(
        vector,
        ("Degree_1", "Degree_2", "Octave_Degree_1", "Octave_Degree_2"),
    )

    assert score.pitch_cost_oct1 == pytest.approx(100.0 / 11.0)
    assert score.pitch_cost_oct2 == pytest.approx(400.0 / 11.0)
    assert score.pitch_cost == pytest.approx(
        0.6 * score.pitch_cost_oct1 + 0.4 * score.pitch_cost_oct2
    )


def test_shared_fingering_sweeps_once_per_unique_fingering(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def response(self, fingering, target, **_kwargs):
            calls.append(fingering)
            return SimpleNamespace(
                frequencies_hz=np.array([1.0, 2.0, 3.0]),
                impedance=np.ones(3, dtype=complex),
            )

    monkeypatch.setattr(scoring_module, "OpenWInDToneholeModel", FakeModel)
    monkeypatch.setattr(scoring_module, "resonance_peak_rows", lambda *_args: [])

    config = CMAAlgorithmConfig(include_second_register=True, q_reward_weight=0.0)
    scorer = scoring_module.GeometryScorer(KEY, IRISH_FOLK_HYBRID, None, config)
    scorer.score(scorer.genome.default_vector(pipe_length_m(KEY)), tuple(DEGREE_LABELS) + tuple(
        note for note in SECOND_REGISTER_FINGERINGS
    ))

    assert len(calls) == 9
    assert len(set(calls)) == 9


def test_bipop_smoke_respects_global_budget_and_returns_snapped_pareto_result():
    genome = make_genome()
    seed_bore, seed_layout = make_seed(genome)
    config = CMAAlgorithmConfig(
        max_evaluations=20,
        population_size=4,
        sigma0=0.25,
        restarts=9,
        bipop=True,
        random_seed=3,
        include_second_register=False,
        wall_thickness_m=0.0022,
    )
    optimizer = BIPOPGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    optimizer.scorer = FakeScorer(optimizer.genome)

    result = optimizer.run_bipop_optimization(seed_bore, seed_layout, notes=("Degree_1",))

    assert result.evaluations <= config.max_evaluations
    assert result.valid_candidates > 0
    assert result.validation_evaluations > 0
    assert result.pareto_front
    assert {
        "pitch_cost_oct1",
        "pitch_cost_oct2",
        "q_reward",
        "penalties",
        "Q_min",
    }.issubset(result.pareto_front[0])
    assert result.bore.length_m * 10000 == pytest.approx(
        round(result.bore.length_m * 10000)
    )


def test_parallel_resampling_budget_progress_and_cma_plot():
    import cma
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    genome = make_genome()
    bore, layout = make_seed(genome)
    config = CMAAlgorithmConfig(
        max_evaluations=27,
        population_size=4,
        workers=2,
        random_seed=3,
        include_second_register=False,
    )
    optimizer = BIPOPGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    optimizer.scorer = ParallelScorer(optimizer.genome)
    progress = []
    figure = plt.figure()

    def report(item):
        progress.append(item)
        cma.plot(item.plot_prefix, fig=figure.number)
        figure.canvas.draw()

    try:
        result = optimizer.run_bipop_optimization(
            bore, layout, notes=("Degree_1",), progress_callback=report
        )
    finally:
        plt.close(figure)

    assert result.evaluations == config.max_evaluations
    assert result.invalid_candidates > 0
    assert result.valid_candidates + result.invalid_candidates == result.evaluations
    assert len({candidate["Q_min"] for candidate in result.pareto_archive}) == 2
    assert progress
    start = 1
    for item in progress:
        generation = result.pareto_archive[start:item.valid_candidates]
        assert len(generation) == item.population_size
        assert item.mean_cost == pytest.approx(
            np.mean([candidate["total_cost"] for candidate in generation])
        )
        start = item.valid_candidates


def test_parallel_openwind_smoke():
    from tin_whistle_openwind.geometry import WhistleGeometryFactory

    genome = make_genome()
    bore, layout = make_seed(genome)
    mouthpiece = WhistleGeometryFactory().load_mouthpiece("MouthpieceDN16V2")
    config = CMAAlgorithmConfig(
        max_evaluations=5,
        population_size=2,
        workers=2,
        random_seed=3,
        include_second_register=False,
    )
    optimizer = BIPOPGeometryOptimizer(
        KEY, IRISH_FOLK_HYBRID, mouthpiece=mouthpiece, config=config
    )

    result = optimizer.run_bipop_optimization(bore, layout, notes=("Degree_1",))

    assert result.valid_candidates > 0
    assert result.evaluations <= config.max_evaluations
    assert result.pareto_front
    assert "Degree_1" in result.cent_errors


def test_progress_plot_remains_available_across_bipop_restarts(monkeypatch):
    import cma
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original_fmin2 = cma.fmin2

    def short_runs(*args, **kwargs):
        kwargs["options"]["maxiter"] = 1
        return original_fmin2(*args, **kwargs)

    monkeypatch.setattr(cma, "fmin2", short_runs)
    genome = make_genome()
    bore, layout = make_seed(genome)
    config = CMAAlgorithmConfig(
        max_evaluations=30, population_size=4, workers=2, random_seed=3
    )
    optimizer = BIPOPGeometryOptimizer(KEY, IRISH_FOLK_HYBRID, config=config)
    optimizer.scorer = FakeScorer(optimizer.genome)
    generations = []
    figure = plt.figure()

    def report(item):
        generations.append(item.generation)
        cma.plot(item.plot_prefix, fig=figure.number)

    try:
        result = optimizer.run_bipop_optimization(
            bore, layout, notes=("Degree_1",), progress_callback=report
        )
    finally:
        plt.close(figure)

    assert len(generations) >= 2
    assert generations == list(range(1, len(generations) + 1))
    assert result.evaluations <= config.max_evaluations
