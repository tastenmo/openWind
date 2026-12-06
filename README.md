# High D Tin Whistle OpenWind

Poetry project for simulating and optimizing a tapered High D tin whistle.

The baseline model uses OpenWind's supported `InstrumentGeometry` and frequency-domain impedance solver. OpenWind 0.12.4 accepts `radius_out` for linear conical side holes, so the configured inner and outer hole diameters are passed directly into the acoustic model as well as reported for manufacturing.

## CMA-ES refinement

The scalar CMA-ES API starts from the Stage 2 geometry or a compatible
archived winner and minimizes the root-relative pitch cost minus the bounded Q
reward. For example:

```python
from tin_whistle_openwind import CMAAlgorithmConfig, WhistleDesignPipeline

pipeline = WhistleDesignPipeline("Soprano_D", mouthpiece_name="MouthpieceDN16V4")
bore = pipeline.run_stage_1_length_endhole_optimization(starting_bore_radius_m=0.0065)
holes = pipeline.run_stage_2_tonehole_optimization(bore)
result = pipeline.run_cma_refinement(
    pipeline.tonehole_result.bore, holes,
    CMAAlgorithmConfig(random_seed=42, max_evaluations=3000),
)
design = pipeline.run_stage_3_undercut_optimization(result.bore, result.layout)
```

Stage 2 uses 0.9 mm chimney heights by default. To fit a seed with a different
height, pass `chimney_height_m=0.0022` to `run_stage_2_tonehole_optimization`;
CMA can subsequently vary the individual chimney heights.

The evaluation limit counts unique normalized candidates including the seed,
loaded winners and local refinement; a generation is not evaluated if it would
exceed the limit.

The optimization notebook passes `resume=True` to `run_cma_refinement`.
Repeated executions on the same pipeline retain the complete CMA strategy
(mean, covariance, sigma, evolution paths and random generator), score cache
and best candidate. Each execution gets another configured generation and
evaluation budget. `generations` and `evaluations` count the current execution;
`total_generations`, `total_evaluations` and `resumed` describe the in-memory
session. Logbooks also record cumulative generation/evaluation counters.
Each completed execution writes a separate logbook; it does not append to the
previous execution's file. The notebook prints the cumulative and per-execution
generation numbers, sigma used, and population cost minimum, median and maximum.
For other callers, `diagnostics_callback` receives a `CMAGenerationProgress`
object even when logbook writing is disabled; the existing three-argument
`progress_callback` remains available.
Seed, notes and configuration must stay unchanged when resuming. Use
`resume=False` (the API default) to explicitly restart. Restarting the notebook
kernel discards all continuation state; the next run can still warm-start from
compatible archived winners. CMA's own convergence stopping criteria remain
active on resume. Local refinement retains its winner separately and does not
recenter the CMA distribution.
Set the notebook run cell's `RESUME_SIGMA` (or pass `resume_sigma` to
`run_cma_refinement`) to a finite positive value to override the global sigma
on each resume. `None` retains the adapted sigma; on a fresh run, the configured
initial `sigma` is used instead. The override preserves the CMA mean, covariance,
evolution paths and random state, and does not recenter on the best candidate.
An already-sampled pending population is evaluated at its original sigma before
the override is applied to the next newly sampled population. If no new
population is sampled, the override remains pending across executions; a new
non-`None` override replaces it. Results and logbooks record the requested,
applied and pending override. CMA convergence stops are not bypassed.
`result.stop_reason`, `result.evaluations` and `result.generations` describe the
actual run. Local refinement is optional and can consume much of the budget.
`result.initial_geometry_penalty` and `result.final_geometry_penalty` expose the
constraint penalty included in each reported cost.
Set `workers=1` for serial evaluation and `logbook_directory` to enable CMA-ES
logs. GA archives are not loaded or modified. CMA-ES reports one scalar best
design, not a Pareto front; its superiority over the former GA has not been
established.

The genetic optimizer remains available for Pareto and population-based
searches; both optimizers use the same normalized genome and geometry penalties.

## Setup

```powershell
poetry install
poetry run python -m ipykernel install --user --name tin-whistle-openwind --display-name "Tin Whistle OpenWind"
poetry run pytest
```

Open `notebooks/01_geometry_and_fingering.ipynb` first. Replace the placeholder `L1` through `L6` positions in `data/design_defaults.yaml` before using optimization results for a physical instrument.

## Layout

- `src/tin_whistle_openwind/`: reusable geometry, fingering, acoustics, optimization, and undercutting code
- `data/`: design inputs and target frequencies
- `notebooks/`: staged experiments, including `genetic_geometry_optimization.ipynb` for defining, running, and analyzing the geometry GA
- `artifacts/`: generated figures and tables
- `tests/`: focused regression tests

The pipeline loads `data/MouthpieceDN16V2.json` by default; pass
`mouthpiece_name="MouthpieceDN16V4"` to `WhistleDesignPipeline` to select the
alternate calibrated geometry. The selected mouthpiece is used consistently
in both optimization stages and recorded in the exported design metadata.
Stage 1 uses the mouthpiece's 6.5 mm exit radius as the constant main-pipe bore
unless a starting radius is supplied. By default it optimizes pipe length and
terminal radius against the key's root and octave resonances, with a linear
20 mm end taper. Set `optimize_endhole=False` on `WhistleDesignPipeline` for a
straight PVC bore; then Stage 1 optimizes length only and keeps the pipe radius
constant through its open end. Pass
`starting_bore_radius_m` to `run_stage_1_length_endhole_optimization` to choose
a different main-pipe radius. The multi-key notebook uses DN16 PVC with a
14.2 mm inner diameter (7.1 mm radius); the calibrated mouthpiece stays unchanged.

Stage 1 provides a provisional length for the unperforated pipe. Stage 2 jointly
optimizes tonehole positions, diameters and pipe length (within +/-5% of Stage 1),
accounting for the acoustic loading of closed tonehole cavities. The Stage 1 bore
profile remains unchanged. The all-closed fundamental is constrained
to within 0.1 cent of its tuning target in the optimization sweep, rather than
traded off against the other notes.
Its acoustic simulation includes the
same mouthpiece geometry and offsets hole positions into the combined instrument
coordinate system. After Stage 2, use `pipeline.tonehole_result.bore` for tables,
simulation and Stage 3/export, rather than the provisional Stage 1 bore.

An optional CMA-ES refinement can search the Stage 2 design jointly. It shares
dimensionless genome coordinates with the genetic optimizer. Bore genes run from
0 to 1, corresponding linearly to radii from 6.5 to 4 mm; the optimized
endhole gene similarly maps to 6.5 to 3 mm. Out-of-range seed radii initialize
at the nearest endpoint. The fixed inlet and, when not optimized, the endhole
are unchanged. Each downstream radius increase, including the endhole, adds
5 × (increase in mm) to the cost. Other genome coordinates remain unbounded
and geometry-limit violations add quadratic penalties. Candidates that cannot
be represented as a valid physical simulation are penalized without being passed
to OpenWind:

Both searches independently optimize each tonehole's inner radius, outer radius,
and chimney height. Inner-radius genes span 2.5–4 mm; seed inner radii outside
that range initialize at the nearest endpoint without changing the input layout.
The outer radius remains a soft-constrained coordinate (2.5–4 mm design range),
and either side of the hole may be wider. Bevel angle and side are derived from
the two radii and chimney height, with no 30° limit. The old `optimize_bevel` and
`independent_hole_geometry` options are deprecated and ignored.

```python
from tin_whistle_openwind import CMAAlgorithmConfig, WhistleDesignPipeline

pipeline = WhistleDesignPipeline("Soprano_D", optimize_endhole=True)
bore = pipeline.run_stage_1_length_endhole_optimization(starting_bore_radius_m=0.0065)
holes = pipeline.run_stage_2_tonehole_optimization(bore)
result = pipeline.run_cma_refinement(
    pipeline.tonehole_result.bore,
    holes,
    config=CMAAlgorithmConfig(
        population_size=20,
        generations=100,
        max_evaluations=3000,
        random_seed=42,
        local_refinement_passes=3,
        logbook_directory="data/cma-logbook",
    ),
)
design = pipeline.run_stage_3_undercut_optimization(result.bore, result.layout)
```

CMA-ES varies the pipe length, tonehole positions and radii, bore radii,
chimney heights and optional endhole radius. Search and mutation coordinates
are dimensionless. Bore, inner tonehole and optimized endhole genes are bounded;
other design limits are penalized rather than clipped. Duplicate genomes are cached, and the evaluation
budget includes the seed, rescored archive candidates, unique CMA-ES candidates
and local-refinement candidates.

Set `workers=1` in `CMAAlgorithmConfig` for serial execution, or supply a positive
worker count. `result.evaluations`, `result.generations` and
`result.stop_reason` report the actual run; `result.stop_reason` distinguishes
CMA stopping, the generation limit and the evaluation budget.

Set `local_refinement_passes` to a positive integer to probe nearby normalized
gene values after each CMA generation. Refinement stops if no
neighbor improves the scalar cost or if the evaluation budget is exhausted.

Completed runs save up to ten distinct best candidates in `data/cma-winners/`.
Only archives with matching seed geometry, mouthpiece, key, tuning, notes,
constraints and scoring settings are loaded. Candidates are rescored, subject
to the evaluation budget, and the best is used as the CMA starting point if it
beats the seed. `initial_cost` still describes the seed.
`result.winner_archive_path`, `result.archive_candidates_loaded` and
`result.warm_start_used` show archive usage. Set `winner_directory=None` to
disable the archive, or choose another directory. Reproducibility requires the
same random seed and archive contents. Interrupted runs are not archived;
existing CMA logbooks are not automatically imported.

Optimized `GeometryDNA` exposes `hole_inner_radii_m` and `hole_outer_radii_m`.
Use `GeometryDNA.from_radius_vector(dna.to_vector())` to decode its physical
vector; the older `from_vector` method remains available for legacy bevel vectors.
Radius-based winners use a new archive context and do not load old bevel genomes.

Set `logbook_directory` to save each completed run as a JSON file. The CMA
notebook uses `data/cma-logbook/`; the API default is `None` (disabled). The
returned `result.logbook_path` identifies the log. GA winners and GA Pareto
archives are not used by CMA-ES.
Each generation records the global CMA step size used and proposed for the next
generation (`sigma_used`, `sigma_next`), and minimum/median/maximum coordinate
standard deviations in normalized search coordinates. These are distribution
statistics before bounds transformation, not measured physical displacements.
The log also records population minimum/median/maximum costs, `search_start_cost`,
and exact-genome counts: `duplicate_candidates` counts repeats within a
generation, `previously_cached_candidates` counts proposals already scored before
that generation, and `new_unique_candidates` counts newly evaluated genomes.
The first two counts can overlap; near-identical genomes are not duplicates.
