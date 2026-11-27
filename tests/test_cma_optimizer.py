import json
from time import perf_counter

import numpy as np
import pytest

from tin_whistle_openwind.cma_optimizer import CMAAlgorithmConfig, CMAGeometryOptimizer
from tin_whistle_openwind.genetic_optimizer import _CandidateScore
from tin_whistle_openwind.geometry import TaperedBoreGeometry, UndercutTonehole
from tin_whistle_openwind.keys import SUPPORTED_KEYS
from tin_whistle_openwind.optimizer import ACTIVE_HOLE_LABELS, ToneholeLayout
from tin_whistle_openwind.pipeline import WhistleDesignPipeline
from tin_whistle_openwind.tuning import IRISH_FOLK_HYBRID


def make_optimizer(**settings):
    bore = TaperedBoreGeometry("seed", [(0, 0.0065), (0.25, 0.0065)])
    layout = ToneholeLayout([
        UndercutTonehole(label, position, 0.006, 0.002)
        for label, position in zip(ACTIVE_HOLE_LABELS, [0.09, 0.12, 0.15, 0.16, 0.19, 0.219])
    ])
    settings.setdefault("winner_directory", None)
    config = CMAAlgorithmConfig(**settings)
    return CMAGeometryOptimizer(
        SUPPORTED_KEYS["Soprano_D"], IRISH_FOLK_HYBRID, bore, layout, config=config,
    )


def fake_score(vector, notes, *, retune):
    cost = float(((vector[13] - 0.5) / 0.1) ** 2)
    bevels = vector[25:31] if len(vector) >= 31 else vector[19:20]
    if np.any((bevels < 0) | (bevels > 3)):
        cost += 1e12
    errors = dict.fromkeys(notes, cost)
    return _CandidateScore(vector.copy(), errors, cost, cost, 0.0, errors, dict.fromkeys(notes), cost)


def test_cma_search_is_reproducible_and_obeys_budget(tmp_path, monkeypatch):
    config = dict(
        population_size=6, generations=8, max_evaluations=30, random_seed=0,
        workers=1, local_refinement_passes=1, logbook_directory=tmp_path,
    )
    outcomes = []
    for _ in range(2):
        optimizer = make_optimizer(**config)
        monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
        reports = []
        result = optimizer.optimize(["Degree_1"], lambda *args: reports.append(args))
        assert result.evaluations <= config["max_evaluations"]
        assert result.final_cost <= result.initial_cost
        assert result.stop_reason == "evaluation_budget"
        assert result.generations == len(reports)
        assert result.logbook_path is not None
        log = json.loads(result.logbook_path.read_text())
        assert log["schema_version"] == 3
        assert log["genome_representation"] == "bounded_radius_seed_centered_normalized"
        assert log["algorithm"] == "cma-es"
        assert log["result"]["evaluations"] == result.evaluations
        assert len(log["generation_history"]) == result.generations
        assert log["generation_history"][0]["sigma_used"] == pytest.approx(1.0)
        assert log["generation_history"][0]["coordinate_std_min"] > 0
        assert log["generation_history"][0]["coordinate_std_max"] >= (
            log["generation_history"][0]["coordinate_std_median"]
        )
        outcomes.append((result.final_cost, result.dna.to_vector(), reports))
    assert outcomes[0][0] == outcomes[1][0]
    np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])
    assert outcomes[0][2] == outcomes[1][2]


def test_budget_of_one_scores_only_seed(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, max_evaluations=1, random_seed=3, workers=1,
        local_refinement_passes=3,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    result = optimizer.optimize(["Degree_1"])
    assert result.evaluations == 1
    assert result.generations == 0
    assert result.stop_reason == "evaluation_budget"
    assert result.final_cost == result.initial_cost


def test_real_cma_proposals_keep_radius_genes_bounded(monkeypatch):
    optimizer = make_optimizer(
        population_size=8, generations=4, max_evaluations=33, workers=1,
        local_refinement_passes=0, random_seed=42,
    )
    observed = []

    def score(vector, notes, *, retune):
        observed.append(vector.copy())
        return fake_score(vector, notes, retune=retune)

    monkeypatch.setattr(optimizer._scorer, "_score", score)
    optimizer.optimize(["Degree_1"])
    indices = optimizer.codec.radius_indices()
    assert len(observed) > 1
    for candidate in observed:
        assert np.all((candidate[indices] >= 0) & (candidate[indices] <= 1))


def test_cma_tells_strategy_penalized_unrepaired_bore_candidate(monkeypatch):
    from types import SimpleNamespace

    from tin_whistle_openwind.optimizer import OpenWInDToneholeModel

    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, workers=1,
        local_refinement_passes=0, optimize_endhole=True, q_reward_weight=0.0,
    )
    physical = optimizer.codec.physical_vector(optimizer.codec.from_geometry())
    physical[7:13] = 0.004
    physical[12] = 0.0041
    physical[-1] = 0.003
    candidate = optimizer.codec.normalized_vector(physical)
    indices, _, _ = optimizer._coordinates(optimizer.codec.from_geometry())
    observed = {}

    class Strategy:
        def __init__(self, x0, sigma, options):
            self.x0 = np.asarray(x0)

        def stop(self):
            return {}

        def ask(self):
            return [candidate[indices], self.x0, self.x0, self.x0]

        def tell(self, samples, values):
            observed["sample"] = samples[0].copy()
            observed["cost"] = values[0]

    simulated = []

    def response(self, fingering, target, *, f_min, f_max, n_points):
        simulated.append(fingering)
        grid = np.linspace(f_min, f_max, n_points)
        amplitude = 1 / np.sqrt(1 + (80 * (grid - target) / target) ** 2)
        return SimpleNamespace(
            frequencies_hz=grid, impedance=1 / amplitude,
            admittance=amplitude, peak_frequency_hz=target,
        )

    monkeypatch.setattr(OpenWInDToneholeModel, "response", response)
    monkeypatch.setattr("tin_whistle_openwind.cma_optimizer.cma.CMAEvolutionStrategy", Strategy)
    optimizer.optimize(["Degree_2"])

    assert observed["sample"] == pytest.approx(candidate[indices])
    assert len(simulated) >= 4
    score = optimizer._scorer._cache[optimizer._scorer._individual_key(candidate)]
    assert score.vector == pytest.approx(candidate)
    assert observed["cost"] == pytest.approx(optimizer.codec.constraint_penalty(candidate))
    assert observed["cost"] >= 0.5


def test_ask_tell_preserves_samples_and_caches_repaired_duplicates(tmp_path, monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=2, random_seed=2,
        workers=1, local_refinement_passes=0, logbook_directory=tmp_path,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    seed = optimizer.codec.from_geometry()
    indices, units, _ = optimizer._coordinates(seed)
    diameter = list(indices).index(13)
    observations = {}

    class Strategy:
        def __init__(self, x0, sigma, options):
            self.x0 = np.asarray(x0)
            self.sigma = sigma
            self.stds = sigma * np.asarray(options["CMA_stds"])

        def stop(self):
            return {}

        def ask(self):
            samples = [self.x0.copy() for _ in range(4)]
            samples[1][diameter] += 0.5
            samples[2][diameter] += 0.5
            observations["samples"] = samples
            return samples

        def tell(self, samples, values):
            observations["told"] = samples
            observations["values"] = values
            self.sigma = 0.75

    monkeypatch.setattr("tin_whistle_openwind.cma_optimizer.cma.CMAEvolutionStrategy", Strategy)
    result = optimizer.optimize(["Degree_1"])
    assert observations["told"] is observations["samples"]
    assert observations["samples"][1][diameter] == pytest.approx(
        seed[13] / units[13] + 0.5
    )
    assert observations["values"][1] == observations["values"][2]
    assert result.evaluations == 2
    assert result.final_cost < result.initial_cost
    log = json.loads(result.logbook_path.read_text())
    row = log["generation_history"][0]
    assert row["duplicate_candidates"] == 2
    assert row["previously_cached_candidates"] == 2
    assert row["new_unique_candidates"] == 1
    assert row["sigma_used"] == 1.0
    assert row["sigma_next"] == 0.75
    assert row["population_cost_min"] == 0.0
    assert row["population_cost_median"] == 12.5
    assert row["population_cost_max"] == 25.0
    assert log["search_start_cost"] == 25.0


def test_log_distinguishes_cross_generation_cache_hits(tmp_path, monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=2, max_evaluations=10, workers=1,
        local_refinement_passes=0, logbook_directory=tmp_path,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)

    class Strategy:
        def __init__(self, x0, sigma, options):
            self.x0 = np.asarray(x0)
            self.sigma = sigma
            self.stds = sigma * np.asarray(options["CMA_stds"])
            self.generation = 0

        def stop(self):
            return {}

        def ask(self):
            self.generation += 1
            samples = [self.x0.copy() for _ in range(4)]
            for index, sample in enumerate(samples):
                sample[13] += (index + (0 if self.generation == 1 else 2)) * 0.1
            return samples

        def tell(self, samples, values):
            pass

    monkeypatch.setattr("tin_whistle_openwind.cma_optimizer.cma.CMAEvolutionStrategy", Strategy)
    result = optimizer.optimize(["Degree_1"])
    first, second = json.loads(result.logbook_path.read_text())["generation_history"]

    assert first["duplicate_candidates"] == second["duplicate_candidates"] == 0
    assert (first["previously_cached_candidates"], first["new_unique_candidates"]) == (1, 3)
    assert (second["previously_cached_candidates"], second["new_unique_candidates"]) == (2, 2)
    assert result.evaluations == 6


def test_archive_warm_start_rescores_and_preserves_seed_baseline(tmp_path, monkeypatch):
    starts = []

    class Strategy:
        def __init__(self, x0, sigma, options):
            self.x0 = np.asarray(x0).copy()
            self.sigma = sigma
            self.stds = sigma * np.asarray(options["CMA_stds"])
            starts.append(self.x0.copy())

        def stop(self):
            return {}

        def ask(self):
            samples = [self.x0.copy() for _ in range(4)]
            samples[0][13] += 0.5
            return samples

        def tell(self, samples, values):
            pass

    monkeypatch.setattr("tin_whistle_openwind.cma_optimizer.cma.CMAEvolutionStrategy", Strategy)
    settings = dict(
        population_size=4, generations=1, max_evaluations=10,
        workers=1, local_refinement_passes=0, winner_directory=tmp_path / "winners",
        logbook_directory=tmp_path / "logs",
    )
    first = make_optimizer(**settings)
    monkeypatch.setattr(first._scorer, "_score", fake_score)
    result = first.optimize(["Degree_1"])
    assert result.final_cost < result.initial_cost
    assert result.winner_archive_path.is_file()
    assert result.archive_candidates_loaded == 0
    assert not result.warm_start_used

    second = make_optimizer(**settings)
    scored = []

    def record_score(vector, notes, *, retune):
        scored.append(vector.copy())
        return fake_score(vector, notes, retune=retune)

    monkeypatch.setattr(second._scorer, "_score", record_score)
    resumed = second.optimize(["Degree_1"])
    indices, units, _ = second._coordinates(second.codec.from_geometry())
    np.testing.assert_allclose(
        starts[1], second.codec.normalized_vector(result.dna.to_vector())[indices]
    )
    archived_genome = second.codec.normalized_vector(result.dna.to_vector())
    assert any(np.allclose(vector, archived_genome, rtol=0.0, atol=1e-12) for vector in scored)
    assert resumed.archive_candidates_loaded > 0
    assert resumed.warm_start_used
    assert resumed.initial_cost == result.initial_cost
    assert resumed.final_cost <= result.final_cost
    assert resumed.evaluations <= settings["max_evaluations"]
    log = json.loads(resumed.logbook_path.read_text())
    assert log["result"]["warm_start_used"] is True
    assert log["archive"]["loaded_genomes"]
    assert log["archive"]["path"] == str(resumed.winner_archive_path)

    different_notes = make_optimizer(**settings)
    monkeypatch.setattr(different_notes._scorer, "_score", fake_score)
    incompatible = different_notes.optimize(["Degree_2"])
    assert incompatible.archive_candidates_loaded == 0
    assert incompatible.winner_archive_path != result.winner_archive_path


def test_archive_winners_are_rescored_before_warm_start(tmp_path, monkeypatch):
    settings = dict(
        population_size=4, generations=1, max_evaluations=10, random_seed=2,
        workers=1, local_refinement_passes=0, winner_directory=tmp_path,
    )
    first = make_optimizer(**settings)
    monkeypatch.setattr(first._scorer, "_score", fake_score)
    first.optimize(["Degree_1"])

    second = make_optimizer(**settings)
    seed = second.codec.from_geometry()

    def seed_preferred_score(vector, notes, *, retune):
        score = fake_score(vector, notes, retune=retune)
        score.cost = float(np.sum((vector - seed) ** 2))
        score.fitness = score.cost
        return score

    monkeypatch.setattr(second._scorer, "_score", seed_preferred_score)
    result = second.optimize(["Degree_1"])
    assert result.archive_candidates_loaded > 0
    assert not result.warm_start_used


def test_archive_loading_respects_evaluation_budget(tmp_path, monkeypatch):
    settings = dict(
        population_size=4, generations=1, workers=1, random_seed=2,
        local_refinement_passes=0, winner_directory=tmp_path,
    )
    first = make_optimizer(**settings, max_evaluations=10)
    monkeypatch.setattr(first._scorer, "_score", fake_score)
    first.optimize(["Degree_1"])
    second = make_optimizer(**settings, max_evaluations=1)
    monkeypatch.setattr(second._scorer, "_score", fake_score)
    result = second.optimize(["Degree_1"])
    assert result.evaluations == 1
    assert result.final_cost == result.initial_cost
    assert result.stop_reason == "evaluation_budget"
    assert not result.warm_start_used


def test_cma_coordinates_are_unbounded_and_dimensionless():
    optimizer = make_optimizer(
        population_size=4, optimize_bevel=False, bore_radius_variation_fraction=0,
    )
    seed = optimizer.codec.from_geometry()
    indices, units, _ = optimizer._coordinates(seed)
    assert not set(range(7, 13)) & set(indices)
    assert set(range(25, 31)).issubset(indices)
    assert np.all(units[25:31] == 1)
    candidate = seed.copy()
    candidate[13] += 100 * units[13]
    encoded = optimizer.codec.repair(candidate)
    assert encoded == pytest.approx(candidate)
    assert optimizer.codec.physical_vector(encoded)[13] > 0.05


@pytest.mark.parametrize("changes", [
    {"max_evaluations": 0}, {"max_evaluations": True}, {"sigma": 0},
    {"sigma": float("nan")}, {"population_size": 3},
])
def test_invalid_cma_config_is_rejected(changes):
    with pytest.raises(ValueError):
        CMAAlgorithmConfig(**changes)


def test_cma_openwind_notebook_scenario():
    pipeline = WhistleDesignPipeline(
        "Soprano_D", optimize_endhole=True, mouthpiece_name="MouthpieceDN16V4",
    )
    started = perf_counter()
    bore = pipeline.run_stage_1_length_endhole_optimization(starting_bore_radius_m=0.0065)
    holes = pipeline.run_stage_2_tonehole_optimization(bore)
    assert pipeline.tonehole_result is not None
    result = pipeline.run_cma_refinement(
        pipeline.tonehole_result.bore, holes,
        CMAAlgorithmConfig(
            population_size=4, generations=1, max_evaluations=5,
            random_seed=42, workers=2, local_refinement_passes=0, winner_directory=None,
        ),
    )
    print(
        f"CMA OpenWInD: initial={result.initial_cost:.6f}, final={result.final_cost:.6f}, "
        f"evaluations={result.evaluations}, stop={result.stop_reason}, "
        f"elapsed={perf_counter() - started:.1f}s"
    )
    assert np.isfinite(result.final_cost)
    assert result.final_cost <= result.initial_cost
    assert 1 <= result.evaluations <= 5
    result.layout.validate(result.bore.length_m)
