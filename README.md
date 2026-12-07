# High D Tin Whistle OpenWind

Poetry project for simulating and optimizing a tapered High D tin whistle.

The baseline model uses OpenWind's supported `InstrumentGeometry` and frequency-domain impedance solver. OpenWind 0.12.4 accepts `radius_out` for linear conical side holes, so the configured inner and outer hole diameters are passed directly into the acoustic model as well as reported for manufacturing.

## CMA-ES refinement

CMA-ES optimizes one canonical 22-parameter genome, normalized to [0, 1]:
`L_body`, three bore decrements `delta_r` (>= 0, so the bore never widens),
six hole positions, six outer hole radii `r_outer`, and six `delta_r_hole`
(`r_inner = r_outer + delta_r_hole`). The mouthpiece, `r_mouthpiece` (6.5 mm),
`r_min` (4 mm), end taper (20 mm) and hole wall thickness (2.7 mm) are fixed.
The bore has three segments joined at `x_split`, the midpoint of L3 and R1.
Holes are angle-free `ConicalTonehole`s. Outer diameters above
`target_max_d_out_m` (6 mm) incur a soft quadratic penalty, reported separately
from the pitch cost and Q reward. Hole spacing and foot clearance are repaired
on the grid before scoring.

```python
from tin_whistle_openwind import CMAAlgorithmConfig, WhistleDesignPipeline

pipeline = WhistleDesignPipeline("Soprano_D", mouthpiece_name="MouthpieceDN16V4")
bore = pipeline.run_stage_1_length_endhole_optimization(starting_bore_radius_m=0.0065)
holes = pipeline.run_stage_2_tonehole_optimization(bore)
result = pipeline.run_cma_refinement(
    pipeline.tonehole_result.bore, holes,
    CMAAlgorithmConfig(random_seed=42, max_evaluations=3000, logbook_directory="data/cma-logbook"),
)
design = pipeline.finalize(result.bore, result.layout)
```

The evaluation limit counts unique candidates including the seed. Set
`workers=1` for serial evaluation. `local_refinement_passes` (default 0) probes
one-grid-step neighbours after each generation; a final polish pass always runs.
`result.stop_reason`, `result.evaluations` and `result.generations` describe the
run. Pass `resume=True` to `run_cma_refinement` to continue the in-memory CMA
session (seed, notes and config must be unchanged); `resume_sigma` overrides sigma
on resume and `diagnostics_callback` receives `CMAGenerationProgress`.
Logbooks (schema 5) are JSON files with `x_split_m`, bore nodes and hole
`(x, r_outer, r_inner, wall_thickness)` rows.

## Setup

```powershell
poetry install
poetry run python -m ipykernel install --user --name tin-whistle-openwind --display-name "Tin Whistle OpenWind"
poetry run pytest
```

Open `notebooks/01_geometry_and_fingering.ipynb` first. Replace the placeholder `L1` through `L6` positions in `data/design_defaults.yaml` before using optimization results for a physical instrument.

## Layout

- `src/tin_whistle_openwind/`: reusable geometry, fingering, acoustics, and optimization code
- `data/`: design inputs and target frequencies
- `notebooks/`: staged experiments, including `genetic_geometry_optimization.ipynb` for the CMA-ES geometry search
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
simulation and export, rather than the provisional Stage 1 bore.

An optional CMA-ES refinement (see above) then searches the Stage 2 design.
