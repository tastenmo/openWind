import json
from dataclasses import replace

import numpy as np
import pytest

from tin_whistle_openwind.genetic_optimizer import (
    GeneticAlgorithmConfig,
    GeneticGeometryOptimizer,
    _CandidateScore,
    _note_objectives,
)
from tin_whistle_openwind.genetic_winners import WinnerArchive
from tin_whistle_openwind.geometry import TaperedBoreGeometry, UndercutTonehole
from tin_whistle_openwind.keys import SUPPORTED_KEYS
from tin_whistle_openwind.optimizer import ACTIVE_HOLE_LABELS, ToneholeLayout
from tin_whistle_openwind.pareto import pareto_order, pareto_select
from tin_whistle_openwind.tuning import IRISH_FOLK_HYBRID


def test_note_objectives_combine_octaves_q_and_fork():
    notes = ("Degree_1", "Degree_2", "Fork_Minor7",
             "Octave_Degree_1", "Octave_Degree_2")
    score = _CandidateScore(
        np.zeros(20), dict.fromkeys(notes, 0.0), 0.0, 0.0, 0.0,
        relative_errors=dict(zip(notes, [2.0, 3.0, 4.0, 5.0, 6.0])),
        q_factors=dict(zip(notes, [40.0, 40.0, None, 80.0, None])),
    )
    objectives = _note_objectives(score, notes, 1.0, 40.0)
    assert list(objectives) == ["Degree_1", "Degree_2", "Fork_Minor7"]
    assert objectives["Degree_1"] == pytest.approx(0.6 * (4 - 0.5) + 0.4 * (25 - 2 / 3))
    assert objectives["Degree_2"] == pytest.approx(0.6 * (9 - 0.5) + 0.4 * 36)
    assert objectives["Fork_Minor7"] == pytest.approx(16)
    assert _note_objectives(score, ("Octave_Degree_2",), 1.0, 40.0) == {"Degree_2": 36}


def test_nondomination_and_crowding_preserve_extremes():
    values = np.array([[0, 4], [2, 2], [4, 0], [3, 3], [4, 4]], dtype=float)
    rank, crowding = pareto_order(values)
    assert rank.tolist() == [0, 0, 0, 1, 2]
    assert np.isinf(crowding[0]) and np.isinf(crowding[2])
    assert set(pareto_select(values, 2)) == {0, 2}
    assert set(pareto_select(values, 10, front_only=True)) == {0, 1, 2}
    with pytest.raises(ValueError, match="finite"):
        pareto_order(np.array([[np.nan]]))


def test_pareto_archive_merges_front_and_keeps_context_distinct(tmp_path):
    context = {"genome_schema": 1, "scoring_revision": 4,
               "selection_mode": "pareto", "objective_names": ["a", "b"]}
    archive = WinnerArchive(tmp_path, context)
    assert archive.path != WinnerArchive(tmp_path, {"genome_schema": 1, "scoring_revision": 4}).path
    genomes = [tuple([float(i)] * 20) for i in range(4)]
    archive.merge_pareto([
        (genomes[0], (0.0, 5.0), (0.0, 4.0)),
        (genomes[1], (0.0, 4.0), (2.0, 2.0)),
    ])
    archive.merge_pareto([
        (genomes[2], (0.0, 3.0), (4.0, 0.0)),
        (genomes[3], (0.0, 1.0), (4.0, 4.0)),
    ])
    assert set(archive.load()) == set(genomes[:3])
    data = json.loads(archive.path.read_text())
    assert all(len(entry["objectives"]) == 2 for entry in data["winners"])
    with pytest.raises(ValueError, match="objective"):
        archive.merge([(genomes[0], (0.0, 0.0))])


def test_pareto_archive_limits_front_and_preserves_extremes(tmp_path):
    context = {"genome_schema": 1, "scoring_revision": 4,
               "selection_mode": "pareto", "objective_names": ["a", "b"]}
    archive = WinnerArchive(tmp_path, context)
    entries = [
        (tuple([float(i)] * 20), (0.0, float(abs(i - 75))), (float(i), float(149 - i)))
        for i in range(150)
    ]
    archive.merge_pareto(entries)
    saved = archive.load()
    assert len(saved) == 100
    assert entries[0][0] in saved and entries[-1][0] in saved
    assert entries[75][0] in saved
    with pytest.raises(ValueError, match="Invalid Pareto"):
        archive.merge_pareto([((1.0,), (0.0, 0.0), (1.0, 2.0))])
    assert len(archive.load()) == 100


def test_pareto_requires_relative_scoring_and_valid_config():
    with pytest.raises(ValueError, match="root_relative_q"):
        GeneticAlgorithmConfig(pareto=True)
    with pytest.raises(ValueError, match="boolean"):
        GeneticAlgorithmConfig(pareto="yes")


def test_pareto_search_retains_tradeoffs_and_logs(tmp_path, monkeypatch):
    bore = TaperedBoreGeometry("seed", [(0.0, 0.0071), (0.23, 0.0071), (0.25, 0.0068)])
    layout = ToneholeLayout([
        UndercutTonehole(label, position, 0.006, 0.003)
        for label, position in zip(ACTIVE_HOLE_LABELS, [0.09, 0.12, 0.15, 0.16, 0.19, 0.219])
    ])
    config = GeneticAlgorithmConfig(
        population_size=6, generations=2, random_seed=42, workers=1, pareto=True,
        root_relative_q=True, retune_closed_root=False, local_refinement_passes=1,
        winner_directory=tmp_path / "winners", logbook_directory=tmp_path / "logs",
    )
    opt = GeneticGeometryOptimizer(SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config)

    def score(vector, notes, *, retune):
        x = vector[13] * 100
        errors = {"Degree_1": float(x - 1), "Degree_2": float(x + 1)}
        cost = sum(e * e for e in errors.values())
        return _CandidateScore(vector.copy(), errors, cost, cost, 0.0, errors, dict.fromkeys(notes))

    original_refine = opt._refine_pareto
    refinement_starts = []

    def record_refinement_start(start, front, notes, executor):
        refinement_starts.append((start, front))
        return original_refine(start, front, notes, executor)

    monkeypatch.setattr(opt, "_score", score)
    monkeypatch.setattr(opt, "_refine_pareto", record_refinement_start)
    reports = []
    result = opt.optimize(["Degree_1", "Degree_2"], progress_callback=lambda *args: reports.append(args))
    assert len(result.pareto_front) > 1
    assert result.final_cost == min(item.cost for item in result.pareto_front)
    assert refinement_starts
    assert all(start.rank == min(score.rank for score in front) for start, front in refinement_starts)
    values = np.asarray([list(item.objectives.values()) for item in result.pareto_front])
    assert np.all(pareto_order(values)[0] == 0)
    assert result.local_refinement_passes_completed > 0
    selected = result.select_pareto(1)
    assert selected.dna is result.pareto_front[1].dna
    assert selected.layout is result.pareto_front[1].layout
    assert selected.final_cost == result.pareto_front[1].cost
    assert selected.relative_cent_errors == result.pareto_front[1].relative_cent_errors
    assert selected.pareto_front is result.pareto_front
    with pytest.raises(ValueError, match="index"):
        result.select_pareto(-1)
    assert len(reports) == 2
    assert result.logbook_path is not None
    log = json.loads(result.logbook_path.read_text())
    assert len(log["result"]["pareto_front"]) == len(result.pareto_front)
    assert all("pareto_front_size" in row for row in log["generation_history"])
    archive = opt._winner_archive(("Degree_1", "Degree_2"))
    assert archive is not None
    expected = {
        tuple(opt.codec.normalized_vector(item.dna.to_vector()))
        for item in result.pareto_front
    }
    archived = np.asarray(archive.load())
    assert archived.shape[0] == len(expected)
    assert all(
        np.any(np.all(np.isclose(archived, genome, rtol=0.0, atol=1e-12), axis=1))
        for genome in expected
    )


def test_pareto_local_refinement_keeps_nondominated_tradeoff(monkeypatch):
    bore = TaperedBoreGeometry("seed", [(0, 0.0071), (0.25, 0.0071)])
    layout = ToneholeLayout([
        UndercutTonehole(label, position, 0.006, 0.003)
        for label, position in zip(ACTIVE_HOLE_LABELS, [0.09, 0.12, 0.15, 0.16, 0.19, 0.219])
    ])
    opt = GeneticGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
        config=GeneticAlgorithmConfig(
            pareto=True, root_relative_q=True, retune_closed_root=False,
            local_refinement_passes=3, winner_directory=None, workers=1,
        ),
    )
    a = opt.codec.from_geometry()
    b = a.copy()
    b[13] += 0.0001
    notes = ("Degree_1", "Degree_2")
    first = _CandidateScore(a, {}, 1, 1, 0, dict(zip(notes, [1.0, 1.0])), dict.fromkeys(notes))
    tradeoff = _CandidateScore(b, {}, 10, 10, 0, dict(zip(notes, [0.0, 2.0])), dict.fromkeys(notes))
    monkeypatch.setattr(opt, "_local_neighbors", lambda vector: [b])
    monkeypatch.setattr(opt, "_evaluate_population", lambda population, notes, executor: [tradeoff])
    front, passes = opt._refine_pareto(first, [first], notes, None)
    assert passes == 1
    assert {score.cost for score in front} == {1, 10}


def test_pareto_search_warm_starts_scalar_archive(tmp_path, monkeypatch):
    bore = TaperedBoreGeometry("seed", [(0, 0.0071), (0.25, 0.0071)])
    layout = ToneholeLayout([
        UndercutTonehole(label, position, 0.006, 0.003)
        for label, position in zip(ACTIVE_HOLE_LABELS, [0.09, 0.12, 0.15, 0.16, 0.19, 0.219])
    ])
    config = GeneticAlgorithmConfig(
        pareto=True, root_relative_q=True, retune_closed_root=False,
        population_size=4, generations=1, workers=1, random_seed=2,
        winner_directory=tmp_path / "winners", logbook_directory=tmp_path / "logs",
    )
    opt = GeneticGeometryOptimizer(SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config)
    notes = ("Degree_1", "Degree_2")
    context = opt._archive_context(notes)
    for key in ("selection_mode", "objective_names", "objective_revision"):
        del context[key]
    archive = WinnerArchive(tmp_path / "winners", context)
    genome = opt.codec.from_geometry()
    genome[13] += 0.0001
    archive.merge([(tuple(genome), (0.0, 0.0))])
    before = archive.path.read_bytes()
    def score(vector, notes, *, retune):
        x = float(vector[13] * 10000)
        errors = {"Degree_1": x - 1, "Degree_2": x + 1}
        cost = sum(e * e for e in errors.values())
        return _CandidateScore(vector.copy(), errors, cost, cost, 0.0, errors, dict.fromkeys(notes))
    monkeypatch.setattr(opt, "_score", score)
    monkeypatch.setattr(
        opt, "_initial_population",
        lambda seed, rng, winners: np.repeat(seed[None, :], config.population_size, axis=0),
    )
    result = opt.optimize(notes)
    assert any(
        np.allclose(opt.codec.normalized_vector(item.dna.to_vector()), genome, atol=1e-12)
        for item in result.pareto_front
    )
    assert archive.path.read_bytes() == before
    assert result.logbook_path is not None
    log = json.loads(result.logbook_path.read_text())
    assert log["archive"]["scalar_warm_start_genomes"] == [list(genome)]


def test_pareto_openwind_serial_parallel_agree():
    bore = TaperedBoreGeometry("seed", [(0, 0.0071), (0.25, 0.0071)])
    layout = ToneholeLayout([
        UndercutTonehole(label, position, 0.006, 0.003)
        for label, position in zip(ACTIVE_HOLE_LABELS, [0.09, 0.12, 0.15, 0.16, 0.19, 0.219])
    ])
    notes = ("Degree_1", "Degree_2", "Octave_Degree_1", "Octave_Degree_2")
    config = GeneticAlgorithmConfig(
        pareto=True, root_relative_q=True, retune_closed_root=False,
        include_second_register=True, q_reward_weight=1.0, population_size=4,
        generations=1, random_seed=42, winner_directory=None, workers=1,
        local_refinement_passes=1,
    )
    results = [
        GeneticGeometryOptimizer(
            SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout,
            config=replace(config, workers=workers),
        ).optimize(notes)
        for workers in (1, 2)
    ]
    serial, parallel = results
    assert serial.final_cost == pytest.approx(parallel.final_cost)
    assert serial.evaluations == parallel.evaluations
    assert len(serial.pareto_front) == len(parallel.pareto_front)
    for left, right in zip(serial.pareto_front, parallel.pareto_front):
        assert left.dna.to_vector() == pytest.approx(right.dna.to_vector())
        assert left.objectives == pytest.approx(right.objectives)
        assert set(left.q_factors) == set(notes)
    assert np.all(pareto_order(
        np.array([list(item.objectives.values()) for item in serial.pareto_front])
    )[0] == 0)
