import json
from dataclasses import asdict, replace
from pathlib import Path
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
        assert log["schema_version"] == 4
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


@pytest.mark.parametrize("logging_enabled", [False, True])
def test_generation_diagnostics_match_log_and_legacy_callback(tmp_path, monkeypatch, logging_enabled):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, sigma=0.1,
        random_seed=42, workers=1, local_refinement_passes=0,
        logbook_directory=tmp_path if logging_enabled else None,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    legacy, diagnostics = [], []
    first = optimizer.optimize(
        ["Degree_1"], lambda *args: legacy.append(args),
        resume=True, diagnostics_callback=diagnostics.append,
    )
    second = optimizer.optimize(
        ["Degree_1"], lambda *args: legacy.append(args),
        resume=True, diagnostics_callback=diagnostics.append,
    )
    assert len(diagnostics) == 2
    for index, (report, old_report) in enumerate(zip(diagnostics, legacy), start=1):
        assert report.generation == 1
        assert report.total_generation == index
        assert old_report == (report.generation, report.best_cost, report.unique_candidates_scored)
        assert report.population_cost_min <= report.population_cost_median <= report.population_cost_max
        assert report.sigma_used > 0
    assert diagnostics[0].sigma_used == pytest.approx(0.1)
    assert diagnostics[1].total_unique_candidates_scored == second.total_evaluations == 9
    assert diagnostics[1].unique_candidates_scored == second.evaluations == 4
    if logging_enabled:
        assert first.logbook_path != second.logbook_path
        for result, report in zip((first, second), diagnostics):
            log = json.loads(result.logbook_path.read_text())
            row = log["generation_history"][0]
            assert all(row[key] == value for key, value in asdict(report).items())


def test_resume_matches_uninterrupted_cma_state_and_random_sequence(tmp_path, monkeypatch):
    settings = dict(
        population_size=4, random_seed=42, workers=1, local_refinement_passes=0,
        logbook_directory=tmp_path,
    )
    split = make_optimizer(generations=1, max_evaluations=5, **settings)
    whole = make_optimizer(generations=2, max_evaluations=9, **settings)
    observed = []

    def score(vector, notes, *, retune):
        observed.append(vector.copy())
        return fake_score(vector, notes, retune=retune)

    monkeypatch.setattr(split._scorer, "_score", score)
    monkeypatch.setattr(whole._scorer, "_score", fake_score)
    first = split.optimize(["Degree_1"], resume=True)
    strategy = split._session.strategy
    cache = split._scorer._cache
    reports = []
    second = split.optimize(["Degree_1"], lambda *args: reports.append(args), resume=True)
    uninterrupted = whole.optimize(["Degree_1"])

    assert not first.resumed and second.resumed
    assert split._session.strategy is strategy
    assert split._scorer._cache is cache
    assert len(observed) == 9
    assert first.evaluations == 5 and second.evaluations == 4
    assert second.generations == 1 and second.total_generations == 2
    assert second.total_evaluations == 9
    assert reports[-1][0] == 1 and reports[-1][2] == 4
    assert second.initial_cost == first.initial_cost
    assert second.final_cost == uninterrupted.final_cost
    for attr in ("mean", "pc", "pc2"):
        np.testing.assert_array_equal(getattr(strategy, attr), getattr(whole._session.strategy, attr))
    np.testing.assert_array_equal(strategy.sm.C, whole._session.strategy.sm.C)
    np.testing.assert_array_equal(
        strategy.adapt_sigma.ps, whole._session.strategy.adapt_sigma.ps
    )
    assert strategy.sigma == whole._session.strategy.sigma
    assert list(cache) == list(whole._scorer._cache)
    log = json.loads(second.logbook_path.read_text())
    assert log["resumed"] and log["evaluations_before"] == 5
    assert log["generations_before"] == 1
    assert log["search_start_cost"] == first.final_cost
    assert log["generation_history"][0]["total_generation"] == 2
    assert log["generation_history"][0]["sigma_used"] == json.loads(
        first.logbook_path.read_text()
    )["generation_history"][-1]["sigma_next"]


def test_resume_keeps_population_pending_at_budget_boundary(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=2, max_evaluations=6, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    first = optimizer.optimize(["Degree_1"], resume=True)
    assert first.generations == 1 and first.stop_reason == "evaluation_budget"
    pending = optimizer._session.pending_samples
    assert pending is not None
    strategy = optimizer._session.strategy
    told = []
    tell = strategy.tell

    def record_tell(samples, costs):
        told.append(samples)
        return tell(samples, costs)

    monkeypatch.setattr(strategy, "tell", record_tell)
    optimizer.optimize(["Degree_1"], resume=True)
    assert told[0] is pending


def test_resume_sigma_overrides_new_population_without_resetting_strategy(tmp_path, monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, sigma=0.1, random_seed=42,
        workers=1, local_refinement_passes=0, logbook_directory=tmp_path,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    reports = []
    first = optimizer.optimize(["Degree_1"], resume=True, resume_sigma=0.02)
    assert first.resume_sigma_requested == 0.02
    assert first.resume_sigma_applied is None
    assert json.loads(first.logbook_path.read_text())["generation_history"][0]["sigma_used"] == 0.1
    strategy = optimizer._session.strategy
    old_mean, old_covariance = strategy.mean.copy(), strategy.sm.C.copy()
    old_pc, old_path = strategy.pc.copy(), strategy.adapt_sigma.ps.copy()
    old_stds = strategy.stds.copy()
    old_sigma = strategy.sigma
    ask = strategy.ask
    snapshots = []

    def observe_ask():
        snapshots.append((strategy.sigma, strategy.mean.copy(), strategy.sm.C.copy(),
                          strategy.pc.copy(), strategy.adapt_sigma.ps.copy(), strategy.stds.copy()))
        return ask()

    monkeypatch.setattr(strategy, "ask", observe_ask)
    resumed = optimizer.optimize(
        ["Degree_1"], resume=True, resume_sigma=0.02, diagnostics_callback=reports.append,
    )
    assert optimizer._session.strategy is strategy
    assert snapshots[0][0] == pytest.approx(0.02)
    for actual, expected in zip(snapshots[0][1:5], (old_mean, old_covariance, old_pc, old_path)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(snapshots[0][5], old_stds * (0.02 / old_sigma))
    assert reports[0].sigma_used == pytest.approx(0.02)
    assert resumed.resume_sigma_applied == pytest.approx(0.02)
    assert resumed.resume_sigma_pending is None
    log = json.loads(resumed.logbook_path.read_text())
    assert log["generation_history"][0]["sigma_used"] == pytest.approx(0.02)
    assert log["result"]["resume_sigma_requested"] == pytest.approx(0.02)
    assert log["result"]["resume_sigma_applied"] == pytest.approx(0.02)


def test_resume_sigma_waits_for_pending_samples_and_survives_budget(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=4, sigma=0.1, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    first = optimizer.optimize(["Degree_1"], resume=True)
    assert first.generations == 0
    pending = optimizer._session.pending_samples
    assert pending is not None
    reports = []
    second = optimizer.optimize(
        ["Degree_1"], resume=True, resume_sigma=0.02, diagnostics_callback=reports.append,
    )
    assert second.generations == 1
    assert reports[0].sigma_used == pytest.approx(0.1)
    assert second.resume_sigma_applied is None
    assert second.resume_sigma_pending == pytest.approx(0.02)
    reports.clear()
    third = optimizer.optimize(["Degree_1"], resume=True, diagnostics_callback=reports.append)
    assert reports[0].sigma_used == pytest.approx(0.02)
    assert third.resume_sigma_requested is None
    assert third.resume_sigma_applied == pytest.approx(0.02)
    assert third.resume_sigma_pending is None


@pytest.mark.parametrize("value", [0.0, -0.01, np.nan, np.inf, True, "0.1"])
def test_invalid_resume_sigma_is_rejected_without_state_change(monkeypatch, value):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    optimizer.optimize(["Degree_1"], resume=True)
    sigma = optimizer._session.strategy.sigma
    with pytest.raises(ValueError, match="resume_sigma must be finite and positive"):
        optimizer.optimize(["Degree_1"], resume=True, resume_sigma=value)
    assert optimizer._session.strategy.sigma == sigma


def test_resume_sigma_requires_resume(monkeypatch):
    optimizer = make_optimizer(population_size=4, workers=1, local_refinement_passes=0)
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    with pytest.raises(ValueError, match="resume_sigma requires resume=True"):
        optimizer.optimize(["Degree_1"], resume_sigma=0.02)
    assert optimizer._session is None


def test_pipeline_resumes_and_new_pipeline_or_explicit_restart_starts_fresh(monkeypatch):
    from tin_whistle_openwind.genetic_optimizer import GeneticGeometryOptimizer

    monkeypatch.setattr(GeneticGeometryOptimizer, "_score", staticmethod(fake_score))
    template = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    bore, holes = template.codec.seed_bore, template.codec.seed_layout
    pipeline = WhistleDesignPipeline("Soprano_D")
    config = template.config
    first = pipeline.run_cma_refinement(bore, holes, config, ["Degree_1"], resume=True)
    strategy = pipeline._cma_optimizer._session.strategy
    second = pipeline.run_cma_refinement(
        bore, holes, config, ["Degree_1"], resume=True, resume_sigma=0.02
    )
    assert second.resumed and second.total_generations == 2
    assert second.resume_sigma_applied == pytest.approx(0.02)
    assert pipeline._cma_optimizer._session.strategy is strategy

    with pytest.raises(ValueError, match="seed or configuration changed"):
        pipeline.run_cma_refinement(
            bore.with_length(bore.length_m * 1.01), holes, config, ["Degree_1"], resume=True
        )
    with pytest.raises(ValueError, match="configuration changed"):
        pipeline.run_cma_refinement(
            bore, holes, replace(config, sigma=0.2), ["Degree_1"], resume=True
        )
    with pytest.raises(ValueError, match="notes or configuration changed"):
        pipeline.run_cma_refinement(bore, holes, config, ["Degree_2"], resume=True)
    restarted = pipeline.run_cma_refinement(bore, holes, config, ["Degree_1"], resume=False)
    assert not restarted.resumed and restarted.total_generations == 1
    assert pipeline._cma_optimizer._session.strategy is not strategy
    assert restarted.final_cost == first.final_cost
    fresh = WhistleDesignPipeline("Soprano_D").run_cma_refinement(
        bore, holes, config, ["Degree_1"], resume=True
    )
    assert not fresh.resumed and fresh.total_evaluations == first.total_evaluations
    assert fresh.final_cost == first.final_cost


def test_resume_preserves_local_refinement_best_and_cache(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=100, random_seed=42,
        workers=1, local_refinement_passes=1,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    first = optimizer.optimize(["Degree_1"], resume=True)
    assert first.local_refinement_evaluations > 0
    best = optimizer._session.best
    scored = optimizer._scorer._evaluations
    second = optimizer.optimize(["Degree_1"], resume=True)
    assert second.final_cost <= best.cost
    assert second.local_refinement_evaluations > 0
    assert second.total_evaluations == scored + second.evaluations
    assert second.evaluations <= optimizer.config.max_evaluations


def test_resume_respects_cma_convergence_stop(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)
    first = optimizer.optimize(["Degree_1"], resume=True)
    monkeypatch.setattr(optimizer._session.strategy, "stop", lambda: {"tolx": 1e-12})
    sigma = optimizer._session.strategy.sigma
    second = optimizer.optimize(["Degree_1"], resume=True, resume_sigma=0.02)
    assert second.resumed and second.evaluations == second.generations == 0
    assert second.total_evaluations == first.total_evaluations
    assert second.stop_reason == "cma_stop: tolx"
    assert second.resume_sigma_applied is None
    assert second.resume_sigma_pending == pytest.approx(0.02)
    assert optimizer._session.strategy.sigma == sigma


def test_notebook_run_cell_resumes_on_reexecution(monkeypatch, capsys, tmp_path):
    from tin_whistle_openwind.genetic_optimizer import GeneticGeometryOptimizer

    monkeypatch.setattr(GeneticGeometryOptimizer, "_score", staticmethod(fake_score))
    template = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, random_seed=42,
        workers=1, local_refinement_passes=0, logbook_directory=tmp_path,
    )
    notebook = json.loads(
        (Path(__file__).parents[1] / "notebooks/genetic_geometry_optimization.ipynb").read_text()
    )
    source = "".join(next(cell for cell in notebook["cells"] if cell["id"] == "ga-run")["source"])
    scope = {
        "pipeline": WhistleDesignPipeline("Soprano_D"),
        "seed_bore": template.codec.seed_bore,
        "seed_layout": template.codec.seed_layout,
        "CMA_CONFIG": template.config,
        "NOTES": ["Degree_1"],
    }
    exec(compile(source, "<notebook-run-cell>", "exec"), scope)
    assert not scope["cma_result"].resumed
    first = scope["cma_result"]
    source_with_override = source.replace("RESUME_SIGMA = None", "RESUME_SIGMA = 0.02")
    assert source_with_override != source
    exec(compile(source_with_override, "<notebook-run-cell>", "exec"), scope)
    assert scope["cma_result"].resumed
    assert scope["cma_result"].total_generations == 2
    assert scope["cma_result"].total_evaluations == 9
    assert scope["cma_result"].resume_sigma_applied == pytest.approx(0.02)
    output = capsys.readouterr().out
    assert "Resumed: True" in output
    assert "Generation 1 (execution 1/1)" in output
    assert "Generation 2 (execution 1/1)" in output
    assert output.count("sigma used=") == 2
    assert output.count("population cost min/median/max=") == 2
    for result in (first, scope["cma_result"]):
        row = json.loads(result.logbook_path.read_text())["generation_history"][0]
        assert f"sigma used={row['sigma_used']:.6g}" in output
        assert (
            f"population cost min/median/max={row['population_cost_min']:.6f}/"
            f"{row['population_cost_median']:.6f}/{row['population_cost_max']:.6f}"
        ) in output


def test_resume_preserves_completed_generation_after_callback_interrupt(monkeypatch):
    optimizer = make_optimizer(
        population_size=4, generations=1, max_evaluations=5, random_seed=42,
        workers=1, local_refinement_passes=0,
    )
    monkeypatch.setattr(optimizer._scorer, "_score", fake_score)

    def interrupt(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        optimizer.optimize(["Degree_1"], interrupt, resume=True)
    result = optimizer.optimize(["Degree_1"], resume=True)
    assert result.resumed and result.total_generations == 2
    assert result.total_evaluations == 9 and result.evaluations == 4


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
