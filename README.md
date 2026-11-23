# High D Tin Whistle OpenWind

Poetry project for simulating and optimizing a tapered High D tin whistle.

The baseline model uses OpenWind's supported `InstrumentGeometry` and frequency-domain impedance solver. OpenWind 0.12.4 accepts `radius_out` for linear conical side holes, so the configured inner and outer hole diameters are passed directly into the acoustic model as well as reported for manufacturing.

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

An optional genetic refinement can search the Stage 2 design jointly. Its
20-gene geometry DNA contains pipe length, six tonehole positions, six bore
radii evaluated at those moving hole positions, six hole diameters, and one
shared chimney bevel angle. Each hole's bore radius can decrease from the
preceding radius by up to a configurable fraction (20% by default), but cannot
increase. The decoded bore interpolates between these radii and stays
non-increasing through the terminal taper. When the endhole is fixed, the hole
radii cannot shrink below it. The search also respects the existing ±5% pipe
length range, 5–8 mm hole diameters, within-hand spacing, hole order,
30 mm bottom-hole clearance, and 0–30° bevel bounds in 5° steps when
bevel optimization is enabled.

```python
from tin_whistle_openwind import GeneticAlgorithmConfig, WhistleDesignPipeline

pipeline = WhistleDesignPipeline("Soprano_D", optimize_endhole=False)
bore = pipeline.run_stage_1_length_endhole_optimization()
holes = pipeline.run_stage_2_tonehole_optimization(bore)
seed_bore = pipeline.tonehole_result.bore
result = pipeline.run_genetic_refinement(
    seed_bore,
    holes,
    config=GeneticAlgorithmConfig(
        population_size=20,
        generations=10,
        random_seed=42,
        include_second_register=True,
        optimize_endhole=True,
        optimize_bevel=False,
    ),
)
design = pipeline.run_stage_3_undercut_optimization(result.bore, result.layout)
```

This example starts with a cylindrical seed and lets the GA vary the six
hole positions, diameters, local bore radii, and the endhole radius in one
search. With `notes=None`, the GA scores eight lower-register targets
(including the fork) and seven upper-register targets (no forks).
The upper notes use their standard fingerings at twice the lower
target, except for the root, which uses the vented fingering. The endhole
radius can decrease by up to 30% from the last hole's bore radius, and the GA
adds a 20 mm terminal taper when the seed is cylindrical. Bevel remains
unchanged in this example. The [genetic notebook](notebooks/genetic_geometry_optimization.ipynb)
instead enables independent conical holes and Q rewards as described below.

The NumPy-based genetic search is opt-in and does not change the existing
staged optimizers. When `Degree_1` is selected, it retunes each candidate's
pipe length within the existing geometry limits before scoring the other
notes. Candidates meeting the 0.1-cent closed-root tolerance rank ahead of
those that miss it; if none meets it, the result reports the closest root
and marks the tolerance as unmet. Use `retune_closed_root=False` to compare
against the original penalty-based search. The result reports the best
geometry, before/after tuning errors and costs, and the number of unique
candidates scored (not the number of acoustic sweeps). A fixed `random_seed`
makes the evolutionary operations reproducible.

Candidate scoring uses CPU worker processes automatically (available logical
CPUs minus one, bounded by population size and the Windows process limit).
Set `workers=1` in `GeneticAlgorithmConfig` for serial execution, or supply a
positive worker count. Worker failures are reported rather than silently
falling back to serial execution.

The best 10 distinct candidates are saved automatically in
`data/ga-winners/` and reused for compatible seed geometry, tuning, notes,
mouthpiece, constraints and scoring settings. Saved candidates are rescored
before use; they do not displace the seed, and a small population admits only
as many as fit. Rescoring the archive can add up to 10 evaluations before the
first generation in scalar mode; Pareto mode can additionally rescore up to
100 stored front candidates. Set `winner_directory=None` to disable loading and saving, or
set another directory path. Archives change the initial population, so a fixed
random seed is reproducible only with the same archive snapshot. Restart a
running notebook kernel after updating the optimizer code.

Set `local_refinement_passes` to a positive integer to enable local refinement
in every generation (API default: 0; genetic notebook: 3). In scalar mode,
the best candidate is refined before selection and breeding. Each pass proposes one
0.1 mm or 5-degree step in either direction for every enabled gene, and repairs
and deduplicates the proposals. Repair may also adjust coupled genes.
In scalar mode, the best-ranked improvement is selected, and the search stops
early when no neighbor improves the rank; it does not prove a global optimum.
The improved candidate enters selection, breeding and elitism,
and the better of the final offspring population and baseline is also refined
after the last generation. Each refinement can add at most two candidate
evaluations per enabled gene per pass, before cache hits and duplicates, so
enabling this substantially increases runtime. Generation progress is reported
after refinement; logbook generation rows include its starting cost, passes
and new evaluations. In Pareto mode each report follows offspring evaluation,
while scalar mode reports before breeding. The result's `local_refinement_start_cost` is the first
generation's pre-refinement cost (in Pareto mode, the selected front candidate's
cost); `local_refinement_passes_completed` and
`local_refinement_evaluations` are totals across all generations and the final
refinement. The final cost includes both breeding and refinement, not only
refinement. Evaluations are included in the total and considered for the
winner archive. A lower cost need not imply a smaller root error.

The genetic notebook enables `pareto=True` (API default: `False`). Pareto mode
requires `root_relative_q=True` and keeps the existing scalar search unchanged
when disabled. Each note has one minimization objective: for each available
register, squared scoring error minus `q_reward_weight * Q/(Q+q_reward_scale)`,
combined 60/40 lower/upper and renormalized when only one register exists. The
fork has only a lower-register objective. Roots use absolute errors; other notes
use errors relative to their register root. Missing resonance retains the
1200-cent penalty and unresolved Q earns zero. The 10x root weight applies to
the scalar comparison cost, not the per-note Pareto objectives.

Pareto mode uses nondomination rank and NSGA-II crowding for parent tournaments
and combined parent/offspring survival. Each generation locally refines a
rotating front candidate, considering its neighbors against the front instead
of requiring scalar improvement. Rescored archive candidates are considered
for the front even if they do not fit in the initial population. At most 100 non-dominated designs are kept
using crowding; this is a bounded approximation, not the complete historical
front. A separate context-keyed Pareto archive preserves these trade-offs and
also imports compatible scalar winners as warm-start candidates without
modifying the scalar archive. The selected `result.bore`/`layout` is the
lowest scalar-cost design on the retained front; it is not necessarily best
for every note. `result.pareto_front` exposes each design's geometry, objective
values, absolute and relative errors, and Q factors. The logbook records the
front and per-generation front size. Review trade-offs in the genetic notebook
or the saved-winner review notebook. `result.select_pareto(index)` returns a
result with the chosen design and its own scores, without altering the front.
When using the pipeline, assign that result to `pipeline.genetic_result` before
finalizing its bore and layout; the genetic notebook does this via
`PARETO_INDEX`. The scalar cost is a selection aid, not the Pareto selection
objective.

Set `logbook_directory` to a directory to save each completed GA run as a
separate JSON file. The genetic notebook uses `data/ga-logbook/`; the API
default is `None` (disabled). Each log includes the configuration, starting
RNG state, seed genome, archive context and loaded genomes, generation
history, winner geometry, scores, and repair diagnostics. The returned
`result.logbook_path` identifies the file. The logbook is separate from the
winner archive; failed or interrupted runs are not logged, and write errors
are raised. Logs are written after the winner archive is updated.

Use [the saved-winner review notebook](notebooks/genetic_winner_results.ipynb)
to select an archive and winner without rerunning the optimization. It
reconstructs the saved seed and mouthpiece, recomputes the leaderboard, checks
body geometry, and compares pitch, half-power Q and spectra on a denser
frequency grid. Both the original and GA-adapted seed are shown. The archive is
read only; passive acoustic predictions still require physical validation.

For the alternative scoring used by the genetic notebook, set
`root_relative_q=True` and `retune_closed_root=False`. Pipe length remains a GA
gene but is not retuned while scoring. Each register's root error is measured
against its target and weighted 10 times; other pitch errors are relative to
that register's actual root. With the default `q_reward_weight=0`, cost includes
pitch errors only and Q is diagnostic. A missing
resonance still incurs a 1200-cent pitch error. `relative_cent_errors` reports
the scoring inputs, while `cent_errors` remains absolute. Despite its legacy
name, `root_relative_q` does not add a Q penalty. Each register uses a
weighted mean squared error: divide its weighted squared-error sum by the
sum of note weights (10 for a root, 1 for each other note). Combine these
means as 60% lower and 40% upper; when only one register is selected, its
share becomes 100%.

The genetic notebook enables `independent_hole_geometry=True` and
`optimize_bevel=True`. Each hole independently varies its chimney height
and bore-side conical bevel in 5-degree steps from 0 to 30 degrees. Configure
`max_outer_diameter_m` (notebook: 0.016 m) and `minimum_wall_m` (0.0009 m). Height is on the
0.1 mm grid between the minimum wall and `outer_diameter/2 - local_bore_radius`.
Local exterior radii may vary; this is not a uniform cylindrical outer surface.
The fixed inlet must fit the body envelope or the optimizer raises an error.
Constraints are reapplied after crossover and mutation.

Crossover inherits each corresponding hole's position, local bore radius and
diameter together from one parent. Independent-hole genomes
also inherit that hole's chimney height and bevel from the same parent.
In scalar mode, breeding uses block-specific, three-candidate tournaments when crossover
is enabled by `crossover_rate`. From L1 to R3, hole tournaments score degrees
7 to 2 and their upper-register counterparts. L1 also scores the vented upper
root. A separate root tournament selects pipe length and the optional endhole
radius together. Root errors are absolute; other errors use the relative
scoring inputs when available, or absolute errors in the legacy scoring modes.
Each block score is a normalized weighted mean squared pitch error, using
60/40 register weights and 10x root weights, renormalized for its scored notes.
Each scored block always uses its specialist tournament winner, even if its
block score exceeds that candidate's global pitch cost. Blocks without
associated scored notes use global selection. The fork remains part of global scoring only, and the
legacy shared bevel comes from a global parent.
Elites and final results still use the full global objective, and assembled
children are evaluated against all selected targets. Specialist scores reuse
existing note evaluations; they do not require additional acoustic sweeps.
When crossover is skipped, a global parent is copied before mutation.

Mutation remains per gene: dimensional genes keep their
Gaussian mutations, while selected bevel genes move by exactly +5 or -5 degrees
before repair. At 0 and 30 degrees the step is reflected inward. Bevel steps
use `mutation_rate`, are disabled by `optimize_bevel=False` or
`mutation_scale=0`, and otherwise do not shrink with `mutation_scale`.
Repair can still modify inherited blocks or restrict bevel steps to fit the
neighboring holes and local bore. These operators change random-seed trajectories;
restart a running notebook kernel to use them.

`result.repair_diagnostics` reports offspring proposals by breeding generation:
per-gene standard deviations before and after repair (mm or degrees), the
fraction changed by repair, and duplicate proposals replaced. These samples
include duplicates but exclude elites, initial candidates, and their random
replacements. Before-repair proposals may be infeasible, and the changed
fraction includes grid rounding as well as constraint enforcement; it is not a
constraint-violation rate. The genetic notebook displays both tables.

In this mode, the 5-8 mm hole diameter describes the finger opening.
Following [OpenWInD's conical-hole model](https://files.inria.fr/openwind/docs/examples/technical.Ex8_conical_holes_deviation_pipes.html),
`radius_out = diameter/2` and bore-side `radius = radius_out + height*tan(bevel)`.
The inner opening must fit the local bore, limiting diameters/bevels as needed.
This models a full-height cone, not a short chamfer. Old holes retain their
outward flare; `bevel_side="bore"` explicitly selects inward flaring in
`UndercutTonehole`. Copies, finalization and exports preserve that direction.
With independent geometry disabled, existing seed heights and legacy bevel
behavior remain unchanged.

To reward higher Q, set `q_reward_weight=1.0` and `q_reward_scale=40.0`, as in
the notebook. This requires `root_relative_q=True`. Combined cost is pitch
cost minus the weighted mean of `Q/(Q+scale)`: equal note weights within each
register, then 60% lower / 40% upper (renormalized for a single register).
Higher resolved Q always helps, but the reward cannot exceed its configured
weight. There is no Q threshold or extra low-Q penalty. Unavailable Q earns
zero reward; missing resonances retain their pitch penalty. Negative combined
costs are valid. Results expose `initial_pitch_cost`, `final_pitch_cost`,
`initial_q_reward`, and `final_q_reward` separately from combined cost.
Dense-grid checks and real playing measurements remain necessary.

Scoring revision 4 and explicit genome schemas isolate new winners from old
objectives and conicity conventions. The review notebook supports revisions
1-4; it rescores revisions 1-3 with normalized pitch-only costs and preserves
their original geometry. It uses saved reward/manufacturing settings for new
archives. Historical archives are not rewritten or silently imported into
incompatible searches.

The 18 mm minimum tonehole spacing applies within each hand only (L1-L2,
L2-L3, R1-R2, R2-R3), including measured-impedance inversion. There is no
18 mm minimum between L3 and R1; optimization retains their axial order with
a 0.1 mm numerical clearance. This is not a drill-edge clearance constraint.

The multi-key notebook displays a millimeter drilling table (positions relative
to the pipe start) and separate fingering/tuning tables for both registers.
Each register is simulated independently, including the fork and the vented
upper root. Signed cent errors use the selected temperament; missing resonance
peaks are marked explicitly. This evaluation does not add upper-register notes
to the optimization objective.

Section 5 of the multi-key notebook compares actual impedance and admittance
spectra for all nine standard fingerings (including fork and vented upper root),
using the final design and calibrated mouthpiece. All interior peaks in the
displayed frequency range are tabulated with absolute SI amplitude, half-power
crossings, bandwidth and Q = peak frequency / bandwidth. The threshold is
peak amplitude / sqrt(2), not half prominence. Separate plots compare spectra,
peak heights and Q for Z and Y; flute playing resonances are admittance peaks,
not impedance maxima. Missing crossings and bandwidths spanning fewer than eight
grid intervals have no reported Q and an explicit status. These are bandwidth
estimates for isolated model resonances, not measured playing stability or
modal-fit Q values. Reduce `SPECTRUM_STEP_HZ` to check numerical convergence.
