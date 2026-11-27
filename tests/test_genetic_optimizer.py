from dataclasses import replace
import json
from unittest.mock import Mock

import numpy as np
import pytest

from tin_whistle_openwind.genetic_optimizer import (
    GeneticAlgorithmConfig,
    GeneticGeometryOptimizer,
    GeometryDNA,
    _CandidateScore,
    _GeometryGenomeCodec,
    normalized_pitch_costs,
    normalized_q_rewards,
)
from tin_whistle_openwind.genetic_winners import WinnerArchive
from tin_whistle_openwind.geometry import (
    MouthpieceGeometry,
    TaperedBoreGeometry,
    UndercutTonehole,
)
from tin_whistle_openwind.keys import SUPPORTED_KEYS
from tin_whistle_openwind.optimizer import ACTIVE_HOLE_LABELS, ToneholeLayout
from tin_whistle_openwind.tuning import IRISH_FOLK_HYBRID


def seed_geometry():
    bore = TaperedBoreGeometry(
        "seed",
        [(0.0, 0.0071), (0.23, 0.0071), (0.25, 0.0068)],
    )
    positions = [0.09, 0.12, 0.15, 0.16, 0.19, 0.219]
    holes = ToneholeLayout(
        [
            UndercutTonehole(label, position, 0.006, 0.003)
            for label, position in zip(ACTIVE_HOLE_LABELS, positions)
        ]
    )
    return bore, holes


def test_geometry_dna_vector_round_trip():
    dna = GeometryDNA(
        0.25,
        np.arange(6, dtype=float),
        np.arange(6, dtype=float) + 0.006,
        np.arange(6, dtype=float) + 0.005,
        7.5,
    )

    decoded = GeometryDNA.from_vector(dna.to_vector())

    assert decoded.pipe_length_m == pytest.approx(dna.pipe_length_m)
    assert decoded.hole_positions_m == pytest.approx(dna.hole_positions_m)
    assert decoded.bore_radii_at_holes_m == pytest.approx(dna.bore_radii_at_holes_m)
    assert decoded.hole_diameters_m == pytest.approx(dna.hole_diameters_m)
    assert decoded.bevel_deg == pytest.approx(dna.bevel_deg)
    with pytest.raises(ValueError, match="20 genes, or 21"):
        GeometryDNA.from_vector(np.zeros(19))


def test_codec_round_trips_bounded_radius_and_unbounded_other_genes():
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    seed = codec.from_geometry()
    assert seed[:25] == pytest.approx(np.zeros(25))
    assert seed[25:31] == pytest.approx([1 / 3] * 6)
    assert codec.physical_dna(seed).pipe_length_m == pytest.approx(bore.length_m)

    proposal = seed.copy()
    proposal[0] = 12.0
    proposal[1:7] = np.arange(6, dtype=float) + 10.0
    assert codec.repair(proposal) == pytest.approx(proposal)
    assert codec.physical_vector(proposal)[0] == pytest.approx(
        codec._physical_seed[0] + proposal[0] * codec.scales[0]
    )
    assert codec.physical_vector(proposal)[7:13] == pytest.approx([0.0065] * 6)
    assert codec.normalized_vector(codec.physical_vector(proposal)) == pytest.approx(proposal)


@pytest.mark.parametrize("independent", [False, True])
def test_radius_gene_mapping_and_seed_initialization(independent):
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(
        bore, layout, GeneticAlgorithmConfig(
            optimize_endhole=True, independent_hole_geometry=independent,
        ),
    )
    seed = codec.from_geometry()
    assert seed[7:13] == pytest.approx([0.0] * 6)
    assert seed[-1] == pytest.approx(0.0)
    assert bore.segments[0][1] == 0.0071
    genome = seed.copy()
    genome[7:13] = [0, 0.25, 0.5, 0.75, 1, 0]
    genome[-1] = 0.5
    physical = codec.physical_vector(genome)
    assert physical[7:13] == pytest.approx(
        [0.0065, 0.005875, 0.00525, 0.004625, 0.004, 0.0065]
    )
    assert physical[-1] == pytest.approx(0.00475)
    assert codec.normalized_vector(physical) == pytest.approx(genome)
    genome[-1] = 1.0
    assert codec.physical_vector(genome)[-1] == pytest.approx(0.003)
    for index in (7, 12, len(genome) - 1):
        for value in (-0.01, 1.01):
            invalid = genome.copy()
            invalid[index] = value
            with pytest.raises(ValueError, match=r"within \[0, 1\]"):
                codec.repair(invalid)


def test_bounded_ga_proposals_and_local_neighbors():
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            optimize_endhole=True, mutation_rate=1.0, mutation_scale=1.0,
            winner_directory=None,
        ),
    )
    rng = np.random.default_rng(42)
    seed = optimizer.codec.from_geometry()
    indices = optimizer.codec.radius_indices()
    candidates = list(optimizer._initial_population(seed, rng))
    for _ in range(100):
        candidates.append(optimizer._child(candidates[-1], seed, rng))
    candidates.extend(optimizer._local_neighbors(seed))
    for candidate in candidates:
        assert np.all((candidate[indices] >= 0) & (candidate[indices] <= 1))
        assert optimizer.codec.repair(candidate) == pytest.approx(candidate)


@pytest.mark.parametrize("inner,outer,height", [
    (0.004, 0.0025, 0.0005),
    (0.0025, 0.004, 0.0005),
    (0.004, 0.004, 0.001),
])
def test_tonehole_radii_round_trip_without_bevel_limit(inner, outer, height):
    _, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.0065, 0.25)
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    physical = codec.physical_vector(codec.from_geometry())
    physical[13:19] = outer
    physical[19:25] = height
    physical[25:31] = inner
    genome = codec.normalized_vector(physical)
    dna = codec.physical_dna(genome)
    decoded_bore, decoded_layout = codec.decode(genome)
    hole = decoded_layout.holes[0]
    restored = GeometryDNA.from_radius_vector(dna.to_vector())

    assert restored.to_vector() == pytest.approx(physical)
    assert hole.radius_in_m == inner
    assert hole.radius_out_m == outer
    assert hole.to_row()[3:5] == [inner, outer]
    assert hole.bevel_side == ("bore" if inner > outer else "outer")
    if inner != outer:
        assert hole.bevel_deg > 30
    assert decoded_bore.segments[0][1] == bore.segments[0][1]


def test_seed_inner_radius_is_bounded_without_modifying_input():
    bore, layout = seed_geometry()
    layout.holes[0] = replace(layout.holes[0], bevel_side="bore", bevel_deg=30)
    original = layout.holes[0].radius_in_m
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    dna = codec.physical_dna(codec.from_geometry())

    assert original > 0.004
    assert layout.holes[0].radius_in_m == original
    assert dna.hole_inner_radii_m[0] == pytest.approx(0.004)
    assert dna.hole_outer_radii_m[0] == pytest.approx(layout.holes[0].radius_out_m)


def test_radius_search_does_not_load_legacy_bevel_archive(tmp_path):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(winner_directory=tmp_path),
    )
    context = optimizer._archive_context(("Degree_1",))
    legacy_context = dict(context, scoring_revision=8, genome_schema=4)
    legacy = WinnerArchive(tmp_path, legacy_context)
    legacy.merge([(tuple(optimizer.codec.from_geometry()), (0.0, 0.0))])
    current = optimizer._winner_archive(("Degree_1",))
    assert current.path != legacy.path
    assert current.load() == []


def test_maximum_inner_radius_does_not_trigger_openwind_junction_warning():
    import warnings
    from tin_whistle_openwind.optimizer import OpenWInDToneholeModel

    _, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.004, 0.25)
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    physical = codec.physical_vector(codec.from_geometry())
    physical[7:13] = 0.004
    physical[13:19] = 0.0025
    physical[19:25] = 0.0012345
    physical[25:31] = 0.004
    decoded_bore, decoded_layout = codec.decode(codec.normalized_vector(physical))

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        impedance = OpenWInDToneholeModel(decoded_bore, decoded_layout).impedance(
            np.linspace(300, 1000, 40), "Degree_2",
        )
    assert np.all(np.isfinite(impedance))
    assert not any("main pipe cannot be smaller" in str(item.message) for item in captured)
    assert all(hole.radius_in_m == 0.004 for hole in decoded_layout.holes)


def test_geometry_violations_are_penalized_without_simulation(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(retune_closed_root=False, winner_directory=None),
    )
    genome = optimizer.codec.from_geometry()
    genome[13] = -10.0
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda *_args: pytest.fail("invalid geometry must not be simulated"),
    )

    score = optimizer._score(genome, ("Degree_1",), retune=False)

    assert score.geometry_penalty > 0
    assert score.cost == score.geometry_penalty + 1e12


def test_soft_geometry_limits_add_penalty_and_still_simulate(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(retune_closed_root=False, winner_directory=None),
    )
    genome = optimizer.codec.from_geometry()
    genome[0] = 1.2
    evaluated = []
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: (
            evaluated.append(vector.copy()) or {note: 0.0 for note in notes}
        ),
    )

    score = optimizer._score(genome, ("Degree_2",), retune=False)

    assert len(evaluated) == 1
    assert score.geometry_penalty > 0
    assert score.pitch_cost == 0
    assert score.cost == score.geometry_penalty


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize(
    ("radii", "end_radius", "expected"),
    [
        ([0.004] * 6, 0.003, 0.0),
        ([0.0065] * 6, 0.0065, 0.0),
        ([0.006, 0.005, 0.0051, 0.0048, 0.0048, 0.004], 0.003, 0.5),
        ([0.006, 0.005, 0.0052, 0.0048, 0.0048, 0.004], 0.003, 1.0),
        ([0.005, 0.006, 0.005, 0.006, 0.005, 0.005], 0.003, 10.0),
        ([0.004] * 6, 0.0041, 0.5),
        ([0.0065, 0.0065, 0.004, 0.004, 0.004, 0.004], 0.003, 0.0),
    ],
)
def test_bore_and_endhole_penalties_apply_exact_ranges_and_widening(
    independent, radii, end_radius, expected,
):
    _, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.0065, 0.25)
    codec = _GeometryGenomeCodec(
        bore, layout,
        GeneticAlgorithmConfig(
            independent_hole_geometry=independent, optimize_endhole=True,
        ),
    )
    physical = codec.physical_vector(codec.from_geometry())
    physical[7:13] = radii
    physical[-1] = end_radius
    genome = codec.normalized_vector(physical)

    assert codec._bore_radius_penalty(codec.physical_dna(genome)) == pytest.approx(
        expected, abs=1e-12
    )
    assert codec.physical_vector(codec.repair(genome)) == pytest.approx(physical)


@pytest.mark.parametrize("end_radius", [0.0029, 0.003, 0.0041, 0.0066])
def test_fixed_endhole_radius_is_included_in_bore_penalty(end_radius):
    _, layout = seed_geometry()
    bore = TaperedBoreGeometry(
        "seed", [(0.0, 0.0065), (0.23, 0.0065), (0.25, end_radius)]
    )
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    physical = codec.physical_vector(codec.from_geometry())
    physical[7:13] = 0.004
    dna = codec.physical_dna(codec.normalized_vector(physical))

    expected = 5 * max(end_radius - 0.004, 0.0) / 0.001
    assert codec._bore_radius_penalty(dna) == pytest.approx(expected)


def test_fixed_inlet_above_range_is_not_penalized_by_itself():
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(
        bore, layout, GeneticAlgorithmConfig(optimize_endhole=True),
    )
    physical = codec.physical_vector(codec.from_geometry())
    physical[7:13] = 0.0065
    physical[-1] = 0.0065

    assert codec._bore_radius_penalty(
        codec.physical_dna(codec.normalized_vector(physical))
    ) == pytest.approx(0.0)


@pytest.mark.parametrize("index", range(6))
def test_each_bore_transition_is_penalized_when_radius_increases(index):
    _, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.005, 0.25)
    codec = _GeometryGenomeCodec(
        bore, layout, GeneticAlgorithmConfig(optimize_endhole=True),
    )
    physical = codec.physical_vector(codec.from_geometry())
    physical[7:13] = 0.005
    physical[7 + index] = 0.0051
    physical[-1] = 0.003

    assert codec._bore_radius_penalty(
        codec.physical_dna(codec.normalized_vector(physical))
    ) == pytest.approx(0.5)


def test_bore_widening_is_scored_without_repair(monkeypatch):
    _, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.0065, 0.25)
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            optimize_endhole=True, retune_closed_root=False, winner_directory=None,
        ),
    )
    physical = optimizer.codec.physical_vector(optimizer.codec.from_geometry())
    physical[7:13] = 0.004
    physical[12] = 0.0041
    physical[-1] = 0.003
    genome = optimizer.codec.normalized_vector(physical)
    simulated = []
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: (
            simulated.append(vector.copy()) or {note: 0.0 for note in notes}
        ),
    )

    score = optimizer._evaluate(genome, ("Degree_2",))

    assert len(simulated) == 1
    assert simulated[0] == pytest.approx(genome)
    assert score.vector == pytest.approx(genome)
    assert score.geometry_penalty == pytest.approx(0.5)
    assert score.cost == pytest.approx(0.5)


def test_codec_rejects_nonfinite_genes():
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    genome = codec.from_geometry()
    genome[3] = np.nan

    with pytest.raises(ValueError, match="finite"):
        codec.repair(genome)


@pytest.mark.parametrize("independent", [False, True])
def test_repair_diagnostics_measure_proposals_before_and_after_repair(independent):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, optimize_endhole=True,
            winner_directory=None,
        ),
    )
    seed = optimizer.codec.from_geometry()
    angle_index = 25
    before_a, before_b = seed.copy(), seed.copy()
    before_a[angle_index], before_b[angle_index] = 0.024, 0.048
    samples = [
        (before_a, optimizer.codec.repair(before_a)),
        (before_b, optimizer.codec.repair(before_b)),
    ]

    diagnostic = optimizer._summarize_repair(1, seed, 1, samples)

    assert diagnostic.proposal_count == 2
    assert diagnostic.duplicate_count == 1
    assert diagnostic.gene_names[angle_index] == "inner_radius_L1"
    assert diagnostic.units[angle_index] == "normalized"
    assert diagnostic.before_std[angle_index] == pytest.approx(0.012)
    assert diagnostic.after_std[angle_index] == pytest.approx(0.012)
    assert diagnostic.changed_fraction[angle_index] == pytest.approx(0.0)
    assert diagnostic.gene_names[-1] == "endhole_radius"
    assert diagnostic.units[-1] == "normalized"


def test_optimizer_collects_repair_diagnostics_each_generation(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=2, workers=1, winner_directory=None,
            random_seed=42, retune_closed_root=False,
        ),
    )
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: {note: 0.0 for note in notes},
    )
    result = optimizer.optimize(["Degree_1"])

    assert [d.generation for d in result.repair_diagnostics] == [1, 2]
    for diagnostic in result.repair_diagnostics:
        assert diagnostic.proposal_count == 2
        assert 0 <= diagnostic.duplicate_count <= diagnostic.proposal_count
        assert len(diagnostic.gene_names) == len(result.dna.to_vector())
        assert np.all((0 <= diagnostic.changed_fraction) & (diagnostic.changed_fraction <= 1))
    assert optimizer._repair_samples is None


def test_repair_diagnostics_count_replaced_duplicates(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, workers=1, winner_directory=None,
            random_seed=42, retune_closed_root=False, crossover_rate=0.0,
            mutation_rate=0.0,
        ),
    )
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: {note: 0.0 for note in notes},
    )
    monkeypatch.setattr(
        optimizer, "_tournament", lambda population, scores, rng: population[0],
    )

    diagnostic = optimizer.optimize(["Degree_1"]).repair_diagnostics[0]

    assert diagnostic.proposal_count == 2
    assert diagnostic.duplicate_count == 2
    assert diagnostic.before_std == pytest.approx(np.zeros(len(diagnostic.gene_names)))
    assert diagnostic.after_std == pytest.approx(np.zeros(len(diagnostic.gene_names)))


def test_recording_repair_does_not_change_child_or_random_stream():
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(winner_directory=None),
    )
    seed = optimizer.codec.from_geometry()
    unrecorded_rng = np.random.default_rng(42)
    recorded_rng = np.random.default_rng(42)
    expected = optimizer._child(seed, seed, unrecorded_rng)
    optimizer._repair_samples = []

    actual = optimizer._child(seed, seed, recorded_rng)

    assert actual == pytest.approx(expected)
    assert recorded_rng.random() == unrecorded_rng.random()
    assert len(optimizer._repair_samples) == 1
    before, after = optimizer._repair_samples[0]
    assert after == pytest.approx(actual)
    assert optimizer.codec.repair(before) == pytest.approx(actual)


def test_joint_geometry_genes_decode_to_physical_geometry_without_clipping():
    bore, layout = seed_geometry()
    bore = TaperedBoreGeometry.cylindrical("seed", 0.0071, 0.25)
    layout.holes[1] = replace(layout.holes[1], bevel_deg=3.0)
    codec = _GeometryGenomeCodec(
        bore, layout, GeneticAlgorithmConfig(optimize_endhole=True, optimize_bevel=False)
    )
    genome = codec.from_geometry()
    genome[1:7] += 0.2
    genome[7:13] += 0.1
    genome[13:19] += 0.2
    genome[19] = 1.5
    genome[-1] = 0.5
    decoded_bore, decoded_holes = codec.decode(genome)
    dna = codec.physical_dna(genome)
    assert len(genome) == 32
    assert decoded_holes.positions_m == pytest.approx(
        layout.positions_m + codec.scales[1:7] * 0.2
    )
    assert [hole.radius_out_m for hole in decoded_holes.holes] == pytest.approx(
        [hole.radius_out_m + codec.scales[13] * 0.2 for hole in layout.holes]
    )
    assert [hole.radius_in_m for hole in decoded_holes.holes] == pytest.approx(
        dna.hole_inner_radii_m
    )
    assert decoded_bore.segments[-1][1] == pytest.approx(dna.endhole_radius_m)
    positions, radii = np.asarray(decoded_bore.segments).T
    hole_radii = np.interp(decoded_holes.positions_m, positions, radii)
    assert hole_radii == pytest.approx(dna.bore_radii_at_holes_m)
    assert codec.constraint_penalty(genome) >= 0.0


def test_decoded_bore_preserves_bounded_bore_and_endhole_genes():
    bore, layout = seed_geometry()
    bore = TaperedBoreGeometry(
        "seed",
        [(0.0, 0.0071), (0.10, 0.0071), (0.13, 0.0065),
         (0.23, 0.0071), (0.25, 0.0068)],
    )
    codec = _GeometryGenomeCodec(
        bore, layout, GeneticAlgorithmConfig(optimize_endhole=True)
    )
    genome = codec.from_geometry()
    genome[7:13] = np.arange(6, dtype=float) / 10
    genome[-1] = 0.4

    physical = codec.physical_dna(genome)
    decoded_bore, _ = codec.decode(genome)
    positions, radii = np.asarray(decoded_bore.segments).T

    assert np.interp(physical.hole_positions_m, positions, radii) == pytest.approx(
        physical.bore_radii_at_holes_m
    )
    assert decoded_bore.segments[-1][1] == pytest.approx(physical.endhole_radius_m)
    assert physical.endhole_radius_m == pytest.approx(0.0065 - 0.4 * 0.0035)


def test_fixed_endhole_remains_fixed_while_bore_violations_are_penalized():
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())
    genome = codec.from_geometry()
    genome[7:13] = 0.5

    decoded_bore, _ = codec.decode(genome)
    assert decoded_bore.segments[-1][1] == pytest.approx(bore.segments[-1][1])
    assert codec.constraint_penalty(genome) > 0


def test_incompatible_fixed_endhole_is_a_penalty_not_a_codec_error():
    bore, layout = seed_geometry()
    bore = TaperedBoreGeometry("seed", [(0.0, 0.0071), (0.25, 0.0072)])
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig())

    genome = codec.from_geometry()
    genome[7:13] = 1.0
    assert codec.constraint_penalty(genome) > 0


def test_generation_populations_replace_duplicate_individuals(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"],
        IRISH_FOLK_HYBRID,
        bore,
        layout,
        config=GeneticAlgorithmConfig(
            population_size=8,
            generations=2,
            workers=1,
            winner_directory=None,
            mutation_scale=0.0,
            optimize_endhole=True,
            optimize_bevel=False,
            random_seed=42,
        ),
    )
    monkeypatch.setattr(
        GeneticGeometryOptimizer,
        "_cent_errors",
        lambda self, vector, notes: {note: 0.0 for note in notes},
    )
    monkeypatch.setattr(
        optimizer, "_child", lambda first, second, rng: first.copy()
    )
    evaluated = []
    original_evaluate = optimizer._evaluate

    def record_evaluate(vector, notes):
        evaluated.append(tuple(vector))
        return original_evaluate(vector, notes)

    monkeypatch.setattr(optimizer, "_evaluate", record_evaluate)
    generation_sizes = []

    def record_generation(generation, cost, fitness, evaluations):
        current_generation = evaluated[-optimizer.config.population_size :]
        generation_sizes.append(len(set(current_generation)))

    optimizer.optimize(
        ["Degree_1"], progress_callback=record_generation
    )

    assert generation_sizes == [optimizer.config.population_size] * 2


def test_both_registers_score_standard_fingerings_at_their_tempered_targets(monkeypatch):
    from types import SimpleNamespace

    from tin_whistle_openwind.optimizer import OpenWInDToneholeModel
    from tin_whistle_openwind.tuning import SECOND_REGISTER_FINGERINGS, generate_key_frequencies

    bore, layout = seed_geometry()
    key = SUPPORTED_KEYS["Soprano_D"]
    calls = []

    def response(self, fingering, target, **kwargs):
        calls.append((fingering, target))
        return SimpleNamespace(peak_frequency_hz=target, admittance=np.array([0., 1., 0.]))

    monkeypatch.setattr(OpenWInDToneholeModel, "response", response)
    optimizer = GeneticGeometryOptimizer(
        key, IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            include_second_register=True, mutation_scale=0.0,
            workers=1, winner_directory=None,
        ),
    )
    result = optimizer.optimize()
    assert len(result.cent_errors) == 15
    assert "Fork_Minor7" in result.cent_errors
    assert "Octave_Fork_Minor7" not in result.cent_errors
    assert result.final_cost == pytest.approx(result.final_geometry_penalty)
    targets = generate_key_frequencies(key, IRISH_FOLK_HYBRID)
    fork_targets = [hz for fingering, hz in calls if fingering == "Fork_Minor7"]
    assert fork_targets and all(hz == pytest.approx(targets["Fork_Minor7"]) for hz in fork_targets)
    for label, fingering in SECOND_REGISTER_FINGERINGS.items():
        target = targets[label] if label == "Octave_Degree_1" else 2 * targets[fingering]
        assert any(name == fingering and hz == pytest.approx(target) for name, hz in calls)
        assert result.cent_errors[label] == 0


def test_root_relative_q_scoring_uses_each_register_root(monkeypatch):
    from types import SimpleNamespace

    from tin_whistle_openwind.optimizer import OpenWInDToneholeModel
    from tin_whistle_openwind.tuning import generate_key_frequencies

    bore, layout = seed_geometry()
    key = SUPPORTED_KEYS["Soprano_D"]
    targets = generate_key_frequencies(key, IRISH_FOLK_HYBRID)
    test_notes = {
        "Degree_1": (targets["Degree_1"], 10.0, 20.0),
        "Degree_2": (targets["Degree_2"], 15.0, 80.0),
        "Octave_Degree_1": (targets["Octave_Degree_1"], -8.0, 20.0),
        "Octave_Degree_2": (2 * targets["Degree_2"], -5.0, 80.0),
    }

    def response(self, fingering, target, *, f_min, f_max, n_points):
        _, error, q = min(test_notes.values(), key=lambda row: abs(row[0] - target))
        frequency = target * 2 ** (error / 1200)
        grid = np.linspace(f_min, f_max, n_points)
        amplitude = 1 / np.sqrt(1 + (2 * q * (grid - frequency) / frequency) ** 2)
        return SimpleNamespace(
            frequencies_hz=grid, impedance=1 / amplitude,
            admittance=amplitude, peak_frequency_hz=frequency,
        )

    monkeypatch.setattr(OpenWInDToneholeModel, "response", response)
    optimizer = GeneticGeometryOptimizer(
        key, IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, retune_closed_root=False,
            root_relative_q=True, include_second_register=True, random_seed=42,
        ),
    )
    seed = optimizer.codec.from_geometry()
    score = optimizer._score(seed, list(test_notes), retune=False)

    assert score.vector == pytest.approx(seed)
    assert score.errors == pytest.approx({
        note: values[1] for note, values in test_notes.items()
    })
    assert score.relative_errors == pytest.approx({
        "Degree_1": 10, "Degree_2": 5,
        "Octave_Degree_1": -8, "Octave_Degree_2": 3,
    })
    assert score.q_factors == pytest.approx({
        note: values[2] for note, values in test_notes.items()
    }, rel=0.01)
    expected_pitch = 0.6 * (10 * 10**2 + 5**2) / 11 + 0.4 * (10 * 8**2 + 3**2) / 11
    assert score.pitch_cost == pytest.approx(expected_pitch)
    assert score.cost == pytest.approx(expected_pitch + score.geometry_penalty)
    assert score.fitness == score.cost
    import tin_whistle_openwind.genetic_optimizer as module

    original_peaks = module.resonance_peak_rows

    def unresolved_q(*args):
        return [{**row, "Q": None} for row in original_peaks(*args)]

    monkeypatch.setattr(module, "resonance_peak_rows", unresolved_q)
    without_q = optimizer._score(seed, list(test_notes), retune=False)
    assert all(q is None for q in without_q.q_factors.values())
    assert without_q.cost == pytest.approx(score.cost)
    monkeypatch.setattr(module, "resonance_peak_rows", original_peaks)
    optimizer.config = replace(optimizer.config, q_reward_weight=1.0)
    rewarded = optimizer._score(seed, list(test_notes), retune=False)
    assert rewarded.pitch_cost == pytest.approx(expected_pitch)
    assert rewarded.q_reward == pytest.approx(0.5, abs=0.005)
    assert rewarded.cost == pytest.approx(
        rewarded.pitch_cost - rewarded.q_reward + rewarded.geometry_penalty
    )
    monkeypatch.setattr(module, "resonance_peak_rows", unresolved_q)
    unresolved = optimizer._score(seed, list(test_notes), retune=False)
    assert unresolved.q_reward == 0
    assert unresolved.cost == pytest.approx(expected_pitch + unresolved.geometry_penalty)
    monkeypatch.setattr(module, "resonance_peak_rows", original_peaks)
    optimizer.config = replace(optimizer.config, q_reward_weight=1000)
    high_reward = optimizer._score(seed, list(test_notes), retune=False)
    assert high_reward.cost - high_reward.geometry_penalty < 0


def test_normalized_register_costs_handle_different_note_counts():
    costs = normalized_pitch_costs({
        "Degree_1": 2.0, "Degree_2": 2.0, "Degree_3": 2.0,
        "Octave_Degree_1": 3.0, "Octave_Degree_2": 3.0,
    })
    assert sum(value for note, value in costs.items() if not note.startswith("Octave_")) == pytest.approx(0.6 * 4)
    assert sum(value for note, value in costs.items() if note.startswith("Octave_")) == pytest.approx(0.4 * 9)
    assert costs["Degree_1"] == pytest.approx(10 * costs["Degree_2"])
    assert costs["Octave_Degree_1"] == pytest.approx(10 * costs["Octave_Degree_2"])


@pytest.mark.parametrize("root, note", [
    ("Degree_1", "Degree_2"),
    ("Octave_Degree_1", "Octave_Degree_2"),
])
def test_single_register_cost_is_renormalized(root, note):
    costs = normalized_pitch_costs({root: 2.0, note: 3.0})
    assert sum(costs.values()) == pytest.approx((10 * 4 + 9) / 11)


def test_q_rewards_are_bounded_and_normalized_without_extra_root_weight():
    q = {
        "Degree_1": 40.0, "Degree_2": 40.0, "Degree_3": None,
        "Octave_Degree_1": 80.0,
    }
    rewards = normalized_q_rewards(q)
    assert rewards["Degree_1"] == pytest.approx(rewards["Degree_2"])
    assert rewards["Degree_3"] == 0
    assert sum(rewards.values()) == pytest.approx(0.6 / 3 + 0.4 * 2 / 3)
    assert sum(normalized_q_rewards(q, weight=0).values()) == 0
    single = normalized_q_rewards({"Octave_Degree_1": 40.0})
    assert sum(single.values()) == pytest.approx(0.5)
    higher = normalized_q_rewards({note: 1e6 for note in q})
    assert sum(rewards.values()) < sum(higher.values()) < 1
    assert higher["Degree_1"] > rewards["Degree_1"]


@pytest.mark.parametrize("changes", [
    {"max_outer_diameter_m": float("nan")},
    {"minimum_wall_m": 0.008},
    {"q_reward_scale": 0},
    {"q_reward_weight": -1},
    {"q_reward_weight": 1},
])
def test_invalid_manufacturing_or_q_settings_rejected(changes):
    with pytest.raises(ValueError):
        GeneticAlgorithmConfig(**changes)


@pytest.mark.parametrize("endhole", [None, 0.005])
def test_independent_hole_dna_round_trip(endhole):
    dna = GeometryDNA(
        0.25, np.linspace(0.08, 0.21, 6), np.full(6, 0.006),
        np.full(6, 0.006), 0.0, endhole,
        chimney_heights_m=np.linspace(0.0009, 0.0014, 6),
        hole_bevels_deg=np.arange(6, dtype=float),
    )
    vector = dna.to_vector()
    decoded = GeometryDNA.from_vector(vector)
    assert decoded.to_vector() == pytest.approx(vector)
    assert decoded.chimney_heights_m == pytest.approx(dna.chimney_heights_m)
    assert decoded.hole_bevels_deg == pytest.approx(dna.hole_bevels_deg)
    assert decoded.endhole_radius_m == endhole


@pytest.mark.parametrize("relative", [False, True])
def test_specialist_costs_use_normalized_pitch_and_absolute_roots(relative):
    errors = {
        "Degree_1": 4.0, "Degree_2": 5.0, "Degree_7": 6.0,
        "Fork_Minor7": 7.0, "Octave_Degree_1": 8.0,
        "Octave_Degree_2": 9.0, "Octave_Degree_7": 10.0,
    }
    scoring_errors = {note: value / 2 for note, value in errors.items()}
    score = _CandidateScore(
        np.zeros(32), errors, -100.0, -100.0, 0.0,
        relative_errors=scoring_errors if relative else {},
        q_reward=1000.0,
    )

    blocks = GeneticGeometryOptimizer._breeding_costs([score])

    inputs = scoring_errors if relative else errors
    assert blocks[0] == pytest.approx([sum(normalized_pitch_costs({
        note: errors[note] if note == "Octave_Degree_1" else inputs[note] for note in
        ("Degree_7", "Octave_Degree_7", "Octave_Degree_1")
    }).values())])
    assert blocks[5] == pytest.approx([0.6 * inputs["Degree_2"] ** 2
                                      + 0.4 * inputs["Octave_Degree_2"] ** 2])
    assert blocks[6] == pytest.approx([0.6 * 4.0 ** 2 + 0.4 * 8.0 ** 2])
    assert all(block is None for block in blocks[1:5])


def test_specialist_costs_renormalize_partial_registers():
    score = _CandidateScore(
        np.zeros(20), {"Degree_2": 3.0}, 9.0, 9.0, 0.0,
    )
    blocks = GeneticGeometryOptimizer._breeding_costs([score])
    assert blocks[5] == pytest.approx([9.0])
    assert all(block is None for block in blocks[:5] + blocks[6:])


def test_specialist_costs_reject_nonfinite_errors():
    score = _CandidateScore(
        np.zeros(20), {"Degree_2": float("nan")}, 0.0, 0.0, 0.0,
    )
    with pytest.raises(ValueError, match="consistent finite pitch scores"):
        GeneticGeometryOptimizer._breeding_costs([score])


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("endhole", [False, True])
def test_specialist_child_selects_scored_blocks_without_global_fallback(monkeypatch, independent, endhole):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, optimize_endhole=endhole,
            crossover_rate=1.0, mutation_rate=0.0, winner_directory=None,
        ),
    )
    seed = optimizer.codec.from_geometry()
    population = np.asarray([seed + index for index in range(4)])
    scores = [
        _CandidateScore(vector, {"Degree_1": 0.0}, float(index), float(index), 0.0)
        for index, vector in enumerate(population)
    ]
    monkeypatch.setattr(optimizer, "_tournament", lambda population, scores, rng: population[3])
    monkeypatch.setattr(optimizer, "_child", lambda first, second, rng: first.copy())
    rng = Mock(spec=np.random.Generator)
    rng.random.return_value = 0.0
    rng.integers.return_value = np.array([0, 1, 2])
    # Block 2 must select parent 1 even though its score exceeds global cost.
    costs = [
        np.array([4.0, 1.0, 3.0, 0.0]),
        np.array([4.0, 3.0, 2.0, 0.0]),
        np.array([5.0, 3.0, 4.0, 0.0]),
        None, None, None,
        np.array([4.0, 1.0, 3.0, 0.0]),
    ]

    child = optimizer._specialist_child(
        population, scores, costs, rng
    )

    offsets = [1, 7, 13, 19, 25]
    for hole, parent in enumerate([1, 2, 1, 3, 3, 3]):
        indices = [offset + hole for offset in offsets]
        assert np.array_equal(child[indices], population[parent][indices])
    assert child[0] == population[1][0]
    if endhole:
        assert child[-1] == population[1][-1]
    assert rng.integers.call_count == 4


def test_specialist_child_respects_disabled_crossover(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            crossover_rate=0.0, mutation_rate=0.0, winner_directory=None,
        ),
    )
    seed = optimizer.codec.from_geometry()
    population = np.asarray([seed, seed.copy()])
    scores = [_CandidateScore(seed, {"Degree_2": 0.0}, 0.0, 0.0, 0.0)] * 2
    blocks = optimizer._breeding_costs(scores)
    optimizer._repair_samples = []

    child = optimizer._specialist_child(
        population, scores, blocks, np.random.default_rng(42)
    )

    assert np.array_equal(child, seed)
    assert np.array_equal(optimizer._repair_samples[-1][0], seed)


def test_specialist_breeding_is_used_for_every_offspring(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=2, workers=1, winner_directory=None,
            retune_closed_root=False, random_seed=42,
        ),
    )
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: {note: 0.0 for note in notes},
    )
    breed = Mock(wraps=optimizer._specialist_child)
    monkeypatch.setattr(optimizer, "_specialist_child", breed)

    optimizer.optimize(["Degree_1", "Degree_2"])

    assert breed.call_count == 4


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("endhole", [False, True])
def test_crossover_inherits_complete_hole_blocks(independent, endhole):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, optimize_endhole=endhole,
            crossover_rate=1.0, mutation_rate=0.0, winner_directory=None,
        ),
    )
    first = optimizer.codec.from_geometry()
    second = first.copy()
    second[0] += 0.001
    offsets = [1, 7, 13, 19, 25]
    for offset in offsets:
        second[offset:offset + 6] += 0.0001
    if endhole:
        second[-1] = 0.0002
    original_first, original_second = first.copy(), second.copy()
    optimizer._repair_samples = []
    rng = np.random.default_rng(42)
    inherited = set()

    for _ in range(30):
        child = optimizer._child(first, second, rng)
        proposal = optimizer._repair_samples[-1][0]
        assert child == pytest.approx(optimizer.codec.repair(proposal))
        for hole in range(6):
            indices = [offset + hole for offset in offsets]
            block = proposal[indices]
            if np.array_equal(block, first[indices]):
                inherited.add(0)
            else:
                assert np.array_equal(block, second[indices])
                inherited.add(1)
        assert first[0] <= proposal[0] <= second[0]
        if endhole:
            assert first[-1] <= proposal[-1] <= second[-1]

    assert inherited == {0, 1}
    assert np.array_equal(first, original_first)
    assert np.array_equal(second, original_second)


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("radius_gene", [0.0, 0.5, 1.0])
def test_inner_radius_mutation_is_continuous_in_normalized_coordinates(independent, radius_gene):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, crossover_rate=0.0,
            mutation_rate=1.0, mutation_scale=0.06, winner_directory=None,
        ),
    )
    seed = optimizer.codec.from_geometry()
    radius_slice = slice(25, 31)
    seed[radius_slice] = radius_gene
    optimizer._repair_samples = []
    rng = np.random.default_rng(42)

    for _ in range(20):
        optimizer._child(seed, seed, rng)
        proposal = optimizer._repair_samples[-1][0]
        assert np.all(proposal[radius_slice] != seed[radius_slice])
        assert optimizer.codec.repair(proposal)[radius_slice] == pytest.approx(
            proposal[radius_slice]
        )
        assert optimizer.codec.physical_dna(proposal).hole_inner_radii_m == pytest.approx(
            0.0025 + proposal[radius_slice] * 0.0015
        )
        assert np.any(proposal[:19] != seed[:19])


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("settings", [
    {"mutation_rate": 0.0},
    {"mutation_scale": 0.0},
])
def test_inner_radius_mutation_respects_disabled_settings(independent, settings):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, crossover_rate=0.0,
            winner_directory=None, **settings,
        ),
    )
    seed = optimizer.codec.from_geometry()
    bevel_slice = slice(25, 31)
    optimizer._repair_samples = []
    rng = np.random.default_rng(42)
    for _ in range(20):
        optimizer._child(seed, seed, rng)
        assert np.array_equal(
            optimizer._repair_samples[-1][0][bevel_slice], seed[bevel_slice]
        )


def test_independent_holes_and_offspring_keep_unbounded_genes():
    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(
        independent_hole_geometry=True, optimize_endhole=True,
        mutation_rate=1.0, mutation_scale=1.0, random_seed=11,
        winner_directory=None, workers=1,
    )
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )
    codec = optimizer.codec
    first = codec.from_geometry()
    second = first.copy()
    second[0] = 2.0
    second[13:19] = 2.0
    second[19:25] = 2.0
    second[25:31] = 1.0
    assert codec.repair(second) == pytest.approx(second)
    assert codec.constraint_penalty(second) > codec.constraint_penalty(first)
    rng = np.random.default_rng(42)
    population = np.asarray([first, second])
    scores = [
        _CandidateScore(vector, {f"Degree_{degree}": 0.0 for degree in range(1, 8)},
                        0.0, 0.0, 0.0)
        for vector in population
    ]
    block_costs = optimizer._breeding_costs(scores)
    for vector in [first, second, *[
        optimizer._child(first, second, rng) for _ in range(40)
    ], *[
        optimizer._specialist_child(population, scores, block_costs, rng)
        for _ in range(40)
    ]]:
        assert codec.repair(vector) == pytest.approx(vector, abs=1e-14)
    assert np.any(np.abs(second) > 1)


def test_fixed_body_envelope_violation_is_penalized():
    bore, layout = seed_geometry()
    codec = _GeometryGenomeCodec(bore, layout, GeneticAlgorithmConfig(
        independent_hole_geometry=True, max_outer_diameter_m=0.0159,
    ))
    assert codec.constraint_penalty(codec.from_geometry()) > 0


def test_root_relative_q_penalizes_missing_resonances(monkeypatch):
    from types import SimpleNamespace

    from tin_whistle_openwind.optimizer import OpenWInDToneholeModel

    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            retune_closed_root=False, root_relative_q=True,
        ),
    )
    monkeypatch.setattr(
        OpenWInDToneholeModel, "response",
        lambda self, fingering, target, **kwargs: SimpleNamespace(
            admittance=np.array([1.0, 2.0, 3.0]), peak_frequency_hz=target
        ),
    )

    score = optimizer._score(optimizer.codec.from_geometry(), ["Degree_2"], retune=False)

    assert score.relative_errors["Degree_2"] == 1200.0
    assert score.q_factors["Degree_2"] is None
    assert score.pitch_cost == 1200.0**2
    assert score.cost == pytest.approx(1200.0**2 + score.geometry_penalty)


def test_root_relative_q_requires_retuning_disabled():
    with pytest.raises(ValueError, match="requires retune_closed_root=False"):
        GeneticAlgorithmConfig(root_relative_q=True)


def test_root_relative_q_scoring_runs_against_openwind():
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        mouthpiece=MouthpieceGeometry.load("MouthpieceDN16V2"),
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, random_seed=3,
            workers=1, winner_directory=None,
            retune_closed_root=False, root_relative_q=True,
            include_second_register=True,
        ),
    )
    notes = ["Degree_1", "Degree_2", "Octave_Degree_1", "Octave_Degree_2"]

    result = optimizer.optimize(notes)

    assert np.isfinite(result.final_cost)
    assert set(result.cent_errors) == set(notes)
    assert set(result.relative_cent_errors) == set(notes)
    assert set(result.q_factors) == set(notes)
    assert all(q is None or q > 0 for q in result.q_factors.values())


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_worker_count_rejected(workers):
    with pytest.raises(ValueError, match="workers"):
        GeneticAlgorithmConfig(workers=workers)


@pytest.mark.parametrize("passes", [-1, True, 1.5])
def test_invalid_local_refinement_passes_rejected(passes):
    with pytest.raises(ValueError, match="local_refinement_passes"):
        GeneticAlgorithmConfig(local_refinement_passes=passes)


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("endhole", [False, True])
def test_local_refinement_finds_single_gene_improvement(monkeypatch, independent, endhole):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            independent_hole_geometry=independent, optimize_endhole=endhole,
            retune_closed_root=False, local_refinement_passes=3, workers=1,
            winner_directory=None, max_outer_diameter_m=0.018,
        ),
    )
    seed = optimizer.codec.from_geometry()
    target = seed[13] + 0.04
    seen = []

    def score(vector, notes, *, retune):
        seen.append(vector.copy())
        cost = float(((vector[13] - target) / 0.02) ** 2)
        return _CandidateScore(vector.copy(), {"Degree_2": cost}, cost, cost, 0.0)

    monkeypatch.setattr(optimizer, "_score", score)
    initial = score(seed, ("Degree_2",), retune=False)
    refined, passes = optimizer._refine_local(initial, ("Degree_2",), None)

    assert refined.vector[13] == pytest.approx(target)
    assert refined.cost == pytest.approx(0.0)
    assert passes == 3  # Two improvements and one pass confirming a local optimum.
    assert optimizer._evaluations == len(seen) - 1
    assert all(np.array_equal(optimizer.codec.repair(vector), vector) for vector in seen)
    for index in range(len(seed)):
        assert any(abs(vector[index] - seed[index]) > 1e-10 for vector in seen), index


def test_local_refinement_varies_radii_and_respects_root_penalty(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            optimize_bevel=False, local_refinement_passes=1, workers=1,
            winner_directory=None,
        ),
    )
    seed = optimizer.codec.from_geometry()
    seen = []

    def score(vector, notes, *, retune):
        seen.append(vector.copy())
        # A finite fitness can improve despite a nonzero root violation.
        return _CandidateScore(vector.copy(), {"Degree_1": 0.0}, -1.0, -1.0, 1.0)

    monkeypatch.setattr(optimizer, "_score", score)
    initial = _CandidateScore(seed, {"Degree_1": 0.0}, 0.0, 0.0, 0.0)
    refined, passes = optimizer._refine_local(initial, ("Degree_1",), None)

    assert refined.cost == -1.0
    assert passes == 1
    assert seen and any(vector[25] != seed[25] for vector in seen)


@pytest.mark.parametrize("passes", [0, 3])
def test_local_refinement_integrates_results_archive_and_logbook(tmp_path, monkeypatch, passes):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, retune_closed_root=False, workers=1,
            local_refinement_passes=passes, winner_directory=tmp_path / "winners",
            logbook_directory=tmp_path / "logs",
        ),
    )
    seed = optimizer.codec.from_geometry()
    target = seed[13] + 0.04

    def score(vector, notes, *, retune):
        cost = float(((vector[13] - target) / 0.02) ** 2)
        cost += float(np.sum((vector[:13] - seed[:13]) ** 2) * 0.001)
        cost += float(np.sum((vector[14:19] - seed[14:19]) ** 2) * 0.001)
        cost += float(np.sum((vector[19:] - seed[19:]) ** 2) * 0.001)
        return _CandidateScore(vector.copy(), {"Degree_2": cost}, cost, cost, 0.0)

    monkeypatch.setattr(optimizer, "_score", score)
    monkeypatch.setattr(
        optimizer, "_initial_population",
        lambda seed, rng, winners=(): np.asarray([
            seed + np.eye(1, len(seed), 1)[0] * (index * 0.0001)
            for index in range(optimizer.config.population_size)
        ]),
    )
    result = optimizer.optimize(["Degree_2"])
    assert result.logbook_path is not None
    recorded = json.loads(result.logbook_path.read_text(encoding="utf-8"))
    assert recorded["config"]["local_refinement_passes"] == passes
    assert recorded["result"]["local_refinement_evaluations"] == result.local_refinement_evaluations
    assert recorded["result"]["local_refinement_passes_completed"] == result.local_refinement_passes_completed
    assert result.evaluations >= 1 + result.local_refinement_evaluations
    if passes:
        assert result.local_refinement_start_cost == pytest.approx(4.0)
        assert result.final_cost == pytest.approx(0.0)
        assert result.local_refinement_passes_completed >= 3
        assert result.local_refinement_evaluations > 0
        archive = optimizer._winner_archive(("Degree_2",))
        assert archive is not None
        saved = np.asarray(archive.load())
        assert np.any(np.all(
            np.isclose(
                saved, optimizer.codec.normalized_vector(result.dna.to_vector()),
                rtol=0.0, atol=1e-12,
            ),
            axis=1,
        ))
    else:
        assert result.local_refinement_start_cost is None
        assert result.local_refinement_evaluations == 0
        assert result.local_refinement_passes_completed == 0
        assert 0.0 <= result.final_cost <= result.initial_cost


def test_local_refinement_each_generation_affects_breeding_and_progress(tmp_path, monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=3, elite_count=1,
            mutation_rate=0.0, local_refinement_passes=1, random_seed=42,
            retune_closed_root=False, workers=1, winner_directory=None,
            logbook_directory=tmp_path,
        ),
    )
    seed = optimizer.codec.from_geometry()
    target = seed[13] + 0.08
    breeding_bests = []
    reports = []

    def score(vector, notes, *, retune):
        cost = float(((vector[13] - target) / 0.02) ** 2)
        return _CandidateScore(vector.copy(), {"Degree_2": cost}, cost, cost, 0.0)

    def breed(population, scores, blocks, rng):
        best = min(scores, key=lambda score: score.rank)
        breeding_bests.append((best.cost, population[np.argmin([s.cost for s in scores])][13]))
        return best.vector.copy()

    def replacement(seed, rng, seen):
        for offset in range(1, 100):
            candidate = seed.copy()
            candidate[1] += offset * 0.01
            key = optimizer._individual_key(candidate)
            if key not in seen:
                seen.add(key)
                return candidate
        raise AssertionError("Could not create a distinct replacement")

    monkeypatch.setattr(optimizer, "_score", score)
    monkeypatch.setattr(
        optimizer, "_initial_population",
        lambda seed, rng, winners=(): np.asarray([
            seed + np.eye(1, len(seed), 1)[0] * (index * 0.0001)
            for index in range(optimizer.config.population_size)
        ]),
    )
    monkeypatch.setattr(optimizer, "_specialist_child", breed)
    monkeypatch.setattr(optimizer, "_new_random_individual", replacement)
    result = optimizer.optimize(["Degree_2"], progress_callback=lambda *args: reports.append(args))
    payload = json.loads(result.logbook_path.read_text(encoding="utf-8"))
    history = payload["generation_history"]

    assert [row["best_cost"] for row in history] == pytest.approx([9, 4, 1])
    assert [report[1] for report in reports] == pytest.approx([9, 4, 1])
    assert [breeding_bests[index * 3][0] for index in range(3)] == pytest.approx([9, 4, 1])
    assert [breeding_bests[index * 3][1] for index in range(3)] == pytest.approx(
        [step * 0.02 for step in (1, 2, 3)]
    )
    assert all(row["local_refinement_passes_completed"] == 1 for row in history)
    assert sum(row["local_refinement_evaluations"] for row in history) <= result.local_refinement_evaluations
    assert all(report[3] == row["unique_candidates_scored"] for report, row in zip(reports, history))
    assert result.final_cost <= history[-1]["best_cost"]


def test_worker_count_respects_auto_and_population(monkeypatch):
    import tin_whistle_openwind.genetic_optimizer as module

    bore, layout = seed_geometry()
    if hasattr(module.os, "process_cpu_count"):
        monkeypatch.setattr(module.os, "process_cpu_count", lambda: 8)
    else:
        monkeypatch.setattr(module.os, "cpu_count", lambda: 8)
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(population_size=4, winner_directory=None),
    )
    assert optimizer._worker_count() == 4
    optimizer.config = replace(optimizer.config, workers=1)
    assert optimizer._worker_count() == 1


def test_parallel_and_serial_openwind_results_match():
    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(
        population_size=4, generations=1, random_seed=11,
        retune_closed_root=False, root_relative_q=True, include_second_register=True,
        winner_directory=None, workers=1,
        independent_hole_geometry=True, optimize_endhole=True,
        q_reward_weight=1.0, local_refinement_passes=1,
    )
    notes = ["Degree_1", "Degree_2", "Octave_Degree_1", "Octave_Degree_2"]
    reports = []
    results = []
    for workers in (1, 2):
        run_reports = []
        optimizer = GeneticGeometryOptimizer(
            SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
            mouthpiece=MouthpieceGeometry.load("MouthpieceDN16V2"),
            config=replace(config, workers=workers),
        )
        results.append(optimizer.optimize(notes, progress_callback=lambda *args: run_reports.append(args)))
        reports.append(run_reports)

    serial, parallel = results
    assert parallel.dna.to_vector() == pytest.approx(serial.dna.to_vector())
    assert parallel.final_cost == pytest.approx(serial.final_cost)
    assert parallel.cent_errors == pytest.approx(serial.cent_errors)
    assert parallel.relative_cent_errors == pytest.approx(serial.relative_cent_errors)
    assert parallel.q_factors == pytest.approx(serial.q_factors)
    assert parallel.evaluations == serial.evaluations
    assert parallel.local_refinement_evaluations == serial.local_refinement_evaluations
    assert parallel.local_refinement_passes_completed == serial.local_refinement_passes_completed == 2
    assert parallel.local_refinement_start_cost == pytest.approx(serial.local_refinement_start_cost)
    assert reports[1] == pytest.approx(reports[0])
    assert parallel.final_cost == pytest.approx(
        parallel.final_pitch_cost - parallel.final_q_reward
        + parallel.final_geometry_penalty
    )
    assert 0 < parallel.final_q_reward < 1
    assert all(hole.radius_in_m <= 0.004 for hole in parallel.layout.holes)


def test_worker_errors_propagate_and_executor_closes():
    from concurrent.futures import ProcessPoolExecutor

    from tin_whistle_openwind.genetic_optimizer import _initialize_worker

    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(workers=2, winner_directory=None)
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )
    with ProcessPoolExecutor(
        max_workers=2, initializer=_initialize_worker,
        initargs=(optimizer.key_config, optimizer.tuning, bore, layout, 20.0, None, config),
    ) as executor:
        with pytest.raises(KeyError):
            optimizer._evaluate_population([optimizer.codec.from_geometry()], ("Invalid",), executor)
    with pytest.raises(RuntimeError, match="shutdown"):
        executor.submit(abs, -1)


def test_parallel_cache_scores_duplicate_genomes_once():
    from concurrent.futures import ProcessPoolExecutor

    from tin_whistle_openwind.genetic_optimizer import _initialize_worker

    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(
        workers=2, winner_directory=None, retune_closed_root=False, root_relative_q=True,
    )
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )
    genome = optimizer.codec.from_geometry()
    with ProcessPoolExecutor(
        max_workers=2, initializer=_initialize_worker,
        initargs=(optimizer.key_config, optimizer.tuning, bore, layout, 20.0, None, config),
    ) as executor:
        scores = optimizer._evaluate_population([genome, genome.copy()], ("Degree_1",), executor)
        again = optimizer._evaluate_population([genome], ("Degree_1",), executor)
    assert optimizer._evaluations == 1
    assert scores[0] is scores[1] is again[0]


def test_parallel_warm_start_matches_serial(tmp_path):
    from shutil import copytree

    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(
        population_size=4, generations=1, random_seed=42, workers=1,
        retune_closed_root=False, root_relative_q=True,
        winner_directory=tmp_path / "seed",
    )
    args = (SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout)
    GeneticGeometryOptimizer(*args, config=config).optimize(["Degree_1"])
    copytree(tmp_path / "seed", tmp_path / "serial")
    copytree(tmp_path / "seed", tmp_path / "parallel")

    serial = GeneticGeometryOptimizer(
        *args, config=replace(config, winner_directory=tmp_path / "serial"),
    ).optimize(["Degree_1"])
    parallel = GeneticGeometryOptimizer(
        *args, config=replace(config, workers=2, winner_directory=tmp_path / "parallel"),
    ).optimize(["Degree_1"])

    assert parallel.dna.to_vector() == pytest.approx(serial.dna.to_vector())
    assert parallel.final_cost == pytest.approx(serial.final_cost)
    assert parallel.evaluations == serial.evaluations


def test_winner_archive_reuses_and_rescores_compatible_candidates(tmp_path, monkeypatch):
    bore, layout = seed_geometry()
    scored = []

    def fake_errors(self, vector, notes):
        scored.append(tuple(vector))
        return {note: float((vector[13] * 1000 - 6.3) * 10) for note in notes}

    monkeypatch.setattr(GeneticGeometryOptimizer, "_cent_errors", fake_errors)
    config = GeneticAlgorithmConfig(
        population_size=4, generations=2, random_seed=11, workers=1,
        retune_closed_root=False, winner_directory=tmp_path,
    )
    args = (SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout)
    first = GeneticGeometryOptimizer(*args, config=config)
    first.optimize(["Degree_2"])
    archive = first._winner_archive(("Degree_2",))
    saved = archive.load()
    assert 1 < len(saved) <= 10
    assert len(set(saved)) == len(saved)

    second = GeneticGeometryOptimizer(*args, config=replace(config, random_seed=12))
    assert second._winner_archive(("Degree_2",)).path == archive.path
    assert second._winner_archive(("Degree_3",)).path != archive.path
    changed_score = GeneticGeometryOptimizer(
        *args, config=replace(config, root_relative_q=True)
    )
    assert changed_score._winner_archive(("Degree_2",)).path != archive.path
    changed_bore = TaperedBoreGeometry("seed", [
        (0.0, 0.0072), (0.23, 0.0072), (0.25, 0.0068),
    ])
    changed_geometry = GeneticGeometryOptimizer(
        args[0], args[1], changed_bore, layout, config=config,
    )
    assert changed_geometry._winner_archive(("Degree_2",)).path != archive.path
    captured = []
    initial_population = []
    original = second._initial_population

    def capture(seed, rng, winners=()):
        captured.extend(tuple(winner) for winner in winners)
        population = original(seed, rng, winners)
        initial_population.extend(tuple(candidate) for candidate in population)
        return population

    monkeypatch.setattr(second, "_initial_population", capture)
    scored.clear()
    second.optimize(["Degree_2"])
    assert captured
    simulatable_saved = [
        np.asarray(candidate) for candidate in saved
        if second.codec.is_simulatable(np.asarray(candidate))
    ]
    assert simulatable_saved
    assert all(any(np.allclose(candidate, tested) for tested in scored) for candidate in simulatable_saved)
    assert initial_population[0] == tuple(second.codec.from_geometry())
    assert len(set(initial_population)) == config.population_size
    assert any(candidate in captured for candidate in initial_population[1:])
    assert len(archive.load()) <= 10


def test_logbook_records_completed_runs_and_archive_snapshot(tmp_path, monkeypatch):
    bore, layout = seed_geometry()
    monkeypatch.setattr(
        GeneticGeometryOptimizer, "_cent_errors",
        lambda self, vector, notes: {note: float(vector[13] * 1000) for note in notes},
    )
    config = GeneticAlgorithmConfig(
        population_size=4, generations=2, random_seed=42, workers=1,
        retune_closed_root=False, winner_directory=tmp_path / "winners",
        logbook_directory=tmp_path / "logbook",
        independent_hole_geometry=True, optimize_endhole=True,
    )
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )
    archive = optimizer._winner_archive(("Degree_1",))
    assert archive is not None
    seed = optimizer.codec.from_geometry()
    archive.merge([(tuple(seed), (0.0, 100.0))])
    saved = archive.load()
    reports = []

    result = optimizer.optimize(["Degree_1"], progress_callback=lambda *args: reports.append(args))

    assert result.logbook_path is not None
    assert result.logbook_path.parent == tmp_path / "logbook"
    payload = json.loads(result.logbook_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["config"]["random_seed"] == 42
    assert payload["archive"]["path"] == str(archive.path)
    assert payload["archive"]["context"] == archive.context
    assert payload["genome_representation"] == "bounded_radius_seed_centered_normalized"
    assert archive.context["genome_schema"] == 6
    assert archive.context["scoring_revision"] == 9
    assert result.final_cost == pytest.approx(
        result.final_pitch_cost + result.final_geometry_penalty
    )
    assert payload["archive"]["saved_genomes_at_start"] == [list(v) for v in saved]
    assert payload["initial_rng_state"]["bit_generator"] == "PCG64"
    assert payload["seed_genome"] == pytest.approx(seed)
    assert [row["best_cost"] for row in payload["generation_history"]] == pytest.approx(
        [report[1] for report in reports]
    )
    assert payload["result"]["final_cost"] == pytest.approx(result.final_cost)
    assert payload["result"]["dna"]["hole_bevels_deg"] == pytest.approx(
        result.dna.hole_bevels_deg
    )
    assert len(payload["result"]["repair_diagnostics"]) == config.generations
    assert payload["result"]["repair_diagnostics"][0]["gene_names"][25] == "inner_radius_L1"

    second = optimizer.optimize(["Degree_1"])
    assert second.logbook_path != result.logbook_path
    assert result.logbook_path.exists()
    assert second.logbook_path is not None and second.logbook_path.exists()


def test_logbook_can_be_disabled_and_reports_write_failure(tmp_path, monkeypatch):
    bore, layout = seed_geometry()
    monkeypatch.setattr(
        GeneticGeometryOptimizer, "_cent_errors",
        lambda self, vector, notes: {note: 0.0 for note in notes},
    )
    config = GeneticAlgorithmConfig(
        population_size=4, generations=1, random_seed=42, workers=1,
        retune_closed_root=False, winner_directory=None,
    )
    args = (SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout)
    assert GeneticGeometryOptimizer(*args, config=config).optimize(["Degree_1"]).logbook_path is None
    assert list(tmp_path.iterdir()) == []

    enabled = GeneticGeometryOptimizer(
        *args, config=replace(config, random_seed=None, logbook_directory=tmp_path / "logs"),
    ).optimize(["Degree_1"])
    assert enabled.logbook_path is not None
    payload = json.loads(enabled.logbook_path.read_text(encoding="utf-8"))
    assert payload["archive"]["path"] is None
    assert payload["archive"]["saved_genomes_at_start"] == []
    assert payload["initial_rng_state"]["bit_generator"] == "PCG64"
    assert payload["config"]["random_seed"] is None

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied", encoding="utf-8")
    optimizer = GeneticGeometryOptimizer(*args, config=replace(config, logbook_directory=blocked))
    with pytest.raises(OSError):
        optimizer.optimize(["Degree_1"])


def test_winner_archive_rejects_corruption_and_disable_avoids_files(tmp_path, monkeypatch):
    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(workers=1, winner_directory=tmp_path)
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )
    archive = optimizer._winner_archive(("Degree_1",))
    archive.path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid genetic winner archive"):
        archive.load()
    disabled = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=replace(config, winner_directory=None),
    )
    assert disabled._winner_archive(("Degree_1",)) is None


def test_winner_archive_concurrent_writes_merge(tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    archive = WinnerArchive(tmp_path, {"seed": "same"})
    entries = [
        ((float(index),) * 20, (0.0, float(index)))
        for index in range(20)
    ]
    with ProcessPoolExecutor(max_workers=2) as executor:
        list(executor.map(archive.merge, (entries[:10], entries[10:])))

    assert archive.load() == [entry[0] for entry in entries[:10]]
    payload = json.loads(archive.path.read_text(encoding="utf-8"))
    assert len(payload["winners"]) == 10


def test_new_winner_schema_preserves_negative_costs_and_context(tmp_path):
    bore, layout = seed_geometry()
    config = GeneticAlgorithmConfig(
        independent_hole_geometry=True, optimize_endhole=True,
        root_relative_q=True, retune_closed_root=False, q_reward_weight=1,
        winner_directory=tmp_path,
    )
    args = SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout
    optimizer = GeneticGeometryOptimizer(*args, config=config)
    archive = optimizer._winner_archive(("Degree_1",))
    seed = optimizer.codec.from_geometry()
    other = seed.copy()
    other[1] += 0.0001
    archive.merge([(tuple(seed), (0, -0.5)), (tuple(other), (0, -0.75))])
    assert archive.load() == [tuple(other), tuple(seed)]
    for changes in (
        {"q_reward_weight": 0}, {"q_reward_scale": 50},
        {"max_outer_diameter_m": 0.017}, {"minimum_wall_m": 0.0008},
    ):
        changed = GeneticGeometryOptimizer(*args, config=replace(config, **changes))
        assert changed._winner_archive(("Degree_1",)).path != archive.path
    payload = json.loads(archive.path.read_text())
    payload["winners"][0]["rank"][0] = -1
    archive.path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Invalid genetic winner"):
        archive.load()


def test_genetic_search_is_seeded_and_refines_fitness(monkeypatch):
    bore, layout = seed_geometry()

    def fake_cent_errors(self, vector, notes):
        dna = self.codec.physical_dna(vector)
        return {
            note: 0.0 if note == "Degree_1" else dna.bevel_deg - 8.0
            for note in notes
        }

    monkeypatch.setattr(GeneticGeometryOptimizer, "_cent_errors", fake_cent_errors)
    config = GeneticAlgorithmConfig(
        population_size=12,
        generations=12,
        workers=1,
        winner_directory=None,
        random_seed=42,
    )
    optimizer_args = (
        SUPPORTED_KEYS["Soprano_D"],
        IRISH_FOLK_HYBRID,
        bore,
        layout,
    )
    generation_reports = []

    def record_generation(generation, cost, fitness, evaluations):
        generation_reports.append((generation, cost, fitness, evaluations))

    first = GeneticGeometryOptimizer(*optimizer_args, config=config).optimize(
        ["Degree_1", "Degree_2"],
        progress_callback=record_generation,
    )
    second = GeneticGeometryOptimizer(*optimizer_args, config=config).optimize(
        ["Degree_1", "Degree_2"]
    )

    assert first.final_cost < first.initial_cost
    assert [report[0] for report in generation_reports] == list(
        range(1, config.generations + 1)
    )
    assert all(report[3] > 0 for report in generation_reports)
    assert first.final_fitness == pytest.approx(second.final_fitness)
    assert first.dna.to_vector() == pytest.approx(second.dna.to_vector())
    assert first.root_tuning_satisfied is True
    assert all(0 < hole.position_m < first.bore.length_m for hole in first.layout.holes)


def test_genetic_search_runs_against_openwind():
    bore, layout = seed_geometry()
    layout = ToneholeLayout([
        replace(hole, position_m=hole.position_m - 0.012) for hole in layout.holes
    ])
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"],
        IRISH_FOLK_HYBRID,
        bore,
        layout,
        mouthpiece=MouthpieceGeometry.load("MouthpieceDN16V2"),
        config=GeneticAlgorithmConfig(
            population_size=4,
            generations=1,
            workers=1,
            winner_directory=None,
            random_seed=3,
        ),
    )

    result = optimizer.optimize(["Degree_1"])

    assert result.evaluations > 0
    assert result.bore.length_m == pytest.approx(result.dna.pipe_length_m)
    assert result.root_tuning_satisfied
    assert abs(result.cent_errors["Degree_1"]) <= 0.1
    result.layout.validate(result.bore.length_m)


@pytest.mark.parametrize("retune", [True, False])
def test_length_retuning_allows_an_octave_improvement(monkeypatch, retune):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, mutation_rate=0.0,
            workers=1, winner_directory=None,
            crossover_rate=0.0, retune_closed_root=retune, random_seed=42,
        ),
    )

    def errors(vector, notes):
        length = optimizer.codec.physical_dna(vector).pipe_length_m
        shape = (vector[25] - optimizer.codec.from_geometry()[25]) * 80
        values = {
            "Degree_1": 6000 * (0.25 + 0.0005 * shape - length),
            "Octave_Degree_1": 16 - 2 * shape,
        }
        return {note: values[note] for note in notes}

    def population(seed, rng):
        candidate = seed.copy()
        candidate[25] += 0.1
        return np.array([seed, candidate, candidate, candidate])

    monkeypatch.setattr(optimizer, "_cent_errors", errors)
    monkeypatch.setattr(optimizer, "_initial_population", population)
    result = optimizer.optimize(["Degree_1", "Octave_Degree_1"])

    assert result.initial_cent_errors["Octave_Degree_1"] == 16.0
    expected_bevel = 8.0 if retune else 0.0
    assert result.dna.hole_inner_radii_m[0] == pytest.approx(
        0.003 + (0.00015 if retune else 0.0)
    )
    assert result.bore.length_m == pytest.approx(0.25 + expected_bevel * 0.0005 if retune else 0.25)
    assert result.cent_errors["Octave_Degree_1"] == pytest.approx(16 - 2 * expected_bevel)
    assert result.root_tuning_satisfied is True
    assert result.layout.positions_m == pytest.approx(layout.positions_m)


def test_root_retuning_can_cross_old_length_bounds(monkeypatch):
    bore, layout = seed_geometry()
    optimizer = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            population_size=4, generations=1, mutation_scale=0.0, random_seed=42,
            workers=1, winner_directory=None,
        ),
    )
    monkeypatch.setattr(
        optimizer, "_cent_errors",
        lambda vector, notes: {
            note: 6000 * (0.3 - optimizer.codec.physical_dna(vector).pipe_length_m)
            for note in notes
        },
    )
    result = optimizer.optimize(["Degree_1"])
    assert result.bore.length_m == pytest.approx(0.3)
    assert result.root_tuning_satisfied is True
    assert np.isfinite(result.final_fitness)
