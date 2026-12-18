# Whistle optimizer: genome, geometry, and costs

The optimizer searches a continuous, normalized 22-gene vector
`u ∈ [0, 1]^22`. Genome decoding does not round or snap values during CMA-ES;
manufacturing-grid snapping is reserved for final candidates.

## Genome layout

All distances and radii below are in millimeters unless otherwise stated.
Indices are zero-based.

| Genes | Meaning | Mapping |
| --- | --- | --- |
| `u[0]` | Body length `L_body` | `180 + 80 * u[0]` |
| `u[1:4]` | Bore radii `r_split`, `r_pre_end`, `r_end` | `r_floor + u[1 + i] * (r_ceiling - r_floor)`, `i = 0..2` |
| `u[4:10]` | Six tonehole-position slack weights | Proportional shares of the available position slack |
| `u[10:16]` | Outer tonehole radii `r_outer_1..6` | `2.25 + 1.75 * u[10 + i]`, `i = 0..5` |
| `u[16:22]` | Relative inner-radius fractions | `r_outer_i + u[16 + i] * (4.0 - r_outer_i)`, `i = 0..5` |

The default bore-radius limits are `r_floor = 4.0 mm` and
`r_ceiling = 7.5 mm`. The inlet radius remains fixed at `6.5 mm`. Each of the
three bore nodes is independent, so the profile can taper or widen. The nodes
are `(0, 6.5)`, `(x_split, r_split)`, `(L_body - 20, r_pre_end)`, and
`(L_body, r_end)`, where `x_split = (x_3 + x_4) / 2`.

The six minimum gaps between holes are `[18, 18, 1, 18, 18] mm`. The first
hole is at or after `x_min = 20 mm`, and the last is at or before
`L_body - 30 mm`. For a given body length, the unallocated slack is

```text
slack = (L_body - 30) - 20 - sum([18, 18, 1, 18, 18])
      = L_body - 123 mm
```

The six genes `u[4:10]` are the weights for the slack before hole 1 and in
each of the five inter-hole gaps. They are normalized along with a fixed
`1e-12` trailing weight, which reserves the remaining slack after hole 6.
Each gene is therefore an independent nonnegative weight; minimum gaps are
added separately, so holes stay ordered without position-repair clamping.
At the minimum body length of 180 mm, the available slack is 57 mm.

For each tonehole, the outer radius varies from `2.25` to `4.0 mm`. Its inner
radius interpolates from that outer radius to `4.0 mm` using its relative
fraction gene. This guarantees `r_outer <= r_inner <= 4.0 mm`, without a
dead zone in the inner-radius gene.

The wall/chimney thickness is fixed at `2.2 mm` in the optimizer and is not a
gene. The bore end taper remains `20 mm`.

## Manufacturing-grid snapping

During optimization, decoded geometry retains continuous values. After the
search, each non-dominated candidate is snapped and re-simulated:

- `0.1 mm`: body length, bore radii, and tonehole positions.
- `0.05 mm`: inner and outer tonehole radii.

Snapping preserves the minimum spacings, bounds, and a positive end margin.
The reported final Pareto front contains only successfully re-simulated,
snapped designs. The unsnapped search front and full valid-candidate archive
are also retained in the result and optional JSON logbook.

## Scalar objective used by BIPOP-CMA-ES

The BIPOP-CMA-ES solver minimizes one scalar value:

```text
total_cost = pitch_cost - q_reward
             + outer_diameter_penalty + geometry_penalty
```

Pitch costs are computed separately for the lower and upper registers. The
combined pitch cost remains a 60/40 weighted combination:

```text
pitch_cost = 0.6 * pitch_cost_oct1 + 0.4 * pitch_cost_oct2
```

Within each register, root notes receive 10 times the weight of each other
note before normalization. If root-relative scoring is enabled, non-root
errors are measured relative to their register's root; root errors remain
absolute. A missing resonance incurs a 1200-cent error.

The bounded Q reward uses the configured reward weight and scale, with the
same 60/40 register weighting and equal weighting among notes within each
register:

```text
q_reward_i = note_weight_i * q_reward_weight / (1 + q_reward_scale / Q_i)
```

Unresolved Q values earn no reward. Higher Q lowers the scalar objective
because the reward is subtracted.

The outer-diameter penalty remains soft. With the default 6 mm target and
penalty weight 5:

```text
outer_diameter_penalty =
    5 * sum(max(0, outer_diameter_mm - 6)^2)
```

The geometry penalty remains:

```text
geometry_penalty =
    5 * (sum(fit_excess_mm^2) + end_excess_mm^2)
```

Each `fit_excess_mm` is the amount by which an inner tonehole radius exceeds
90% of the local bore radius. The direct bore-radius bounds make
`end_excess_mm` zero for valid decoded genomes; it remains part of the score
for consistency with the existing objective.

The CMA-ES algorithm and archive remain in the parent process. OpenWInD
candidate evaluations run in separate processes, controlled by
`CMAAlgorithmConfig.workers` (the notebook uses 10). Notes within a candidate
are evaluated sequentially. If OpenWInD reports a numerical or runtime
simulation failure, the objective returns `NaN` so `pycma` can resample the
invalid candidate rather than score it as an artificial high-cost design.
All candidate attempts, including failed attempts and incomplete generations,
count toward the global evaluation budget across restarts. Final snapped
re-simulations are separate from that budget.

The notebook reports the arithmetic mean scalar cost of the accepted
population each generation, excluding rejected/resampled evaluations, and
updates `cma.plot()` from the current run's temporary CMA log.

## Four-objective Pareto selection

Every successfully evaluated candidate is stored with its physical parameters,
scalar cost, per-register pitch costs, Q reward, penalties, per-note cent
errors, and Q metrics. After the BIPOP run, non-dominated designs are selected
by minimizing these four objectives:

```text
(pitch_cost_oct1, pitch_cost_oct2, -q_reward,
 outer_diameter_penalty + geometry_penalty)
```

The first two objectives keep register trade-offs visible, the negative Q
reward makes higher Q preferable, and the final objective combines geometry
penalties. Pareto candidates are snapped and re-simulated before they are
returned as final selectable designs.
