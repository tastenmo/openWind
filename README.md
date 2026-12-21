# High D Tin Whistle OpenWind

Poetry project for simulating and optimizing a tapered High D tin whistle.

The baseline model uses OpenWind's supported `InstrumentGeometry` and frequency-domain impedance solver. OpenWind 0.12.4 accepts `radius_out` for linear conical side holes, so the configured inner and outer hole diameters are passed directly into the acoustic model as well as reported for manufacturing.

## CMA-ES refinement

Use `notebooks/optimization_case_setup.ipynb` to configure the search, generate
the Stage 2 seed and save a new case. Run it outside Jupyter:

```bash
poetry install
poetry run whistle-opt run data/cases/soprano_d_001
# After an interruption:
poetry run whistle-opt run data/cases/soprano_d_001 --resume
```

Alternatively use `python -m tin_whistle_openwind.cli run CASE_DIR` in the
project environment. Inspect completed or interrupted cases with
`notebooks/optimization_case_inspect.ipynb`.

Each case contains `case.json` and `seed.json` (input geometry in metres),
`generations.jsonl` (one summary and best-so-far per generation), `status.json`,
and `checkpoint.pkl`. On completion `result.json` contains the continuous best
and its snapped, re-simulated design. No Pareto archive is produced by this
workflow. The older `genetic_geometry_optimization.ipynb` uses the legacy API.

The evaluation budget includes the seed and attempted candidates; a partial
generation may leave part of the budget unused. Resume continues from the last
completed generation, repeating any interrupted work. Inputs, source and
runtime versions must remain unchanged. A completed case cannot be overwritten.
Only resume checkpoints from trusted sources: Python pickle can execute code.
Q values may be null when the acoustic sweep does not resolve a peak bandwidth.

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
