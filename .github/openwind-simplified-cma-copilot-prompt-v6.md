# GitHub Copilot Instruction / Skill Prompt: Clean-Break Refactoring to Simplified 3-Segment Bore + Angle-Free Conical Tonehole (`r_inner` / `r_outer`) CMA-ES Optimization (v6)

**Role:** Expert Musical Acoustics Engineer & Python Developer  
**Target Repository:** `tastenmo/openWind` (Branch: `cma-es-geometry-optimization`)  
**Target Package:** `src/tin_whistle_openwind/` (OpenWInD `0.12.4`, `cma`, `numpy`, `scipy`)

---

## 1. Objective (Clean Break — No Legacy Compatibility)

Perform a **clean-break refactoring** of `src/tin_whistle_openwind/` (and `tests/` / `notebooks/`) to make the codebase as lean, simple, and maintainable as possible:

- **NO backward compatibility** with old genomes (`schema 1`, `schema 2`, 32-gene DNA, or legacy `winner` JSON formats).
- **DELETE all unused code** (legacy genome encoders/decoders, `UndercutTonehole`, `bevel_deg` / `bevel_side` / `tan(bevel)` angle math, per-hole bore-node genome logic, variable per-hole chimney logic, and obsolete migration/compatibility shims).
- **REMOVE all unused parameters** from configs, dataclasses, functions, and CLI/notebook calls (`optimize_bevel`, `bevel_resolution_deg`, `max_bevel_deg`, `bevel_side`, `max_outer_diameter_m`, `minimum_wall_m`, `independent_hole_geometry`, `bore_radius_variation_fraction`, `genome_schema` selectors, etc.).

Replace them with **one single canonical, angle-free, low-dimensional parameterization (22 parameters)**:

1. **Fixed cylindrical mouthpiece bore** (`MouthpieceDN16V4`, `r_mouthpiece_m = 0.0065 m`, not optimized).
2. **3-segment non-widening main body bore** (`TaperedBoreGeometry`) parameterized via **non-negative taper steps (`delta_r >= 0`)** (`r_0 -> r_split -> r_pre_end -> r_end`), so only cylindrical or tapering (conical) bores are possible by construction.
   - `x_split_m` is **NOT** optimized — it is **computed deterministically as the midpoint between `L3` and `R1`** (`x_split_m = round(0.5 * (x_L3 + x_R1), 4)`).
3. **Fixed constant wall thickness** (`wall_thickness_m = 0.0027 m`) across all 6 toneholes.
4. **Angle-free conical toneholes (`ConicalTonehole`):** parameterized directly by **`r_outer_m`** (finger contact surface) and **`delta_r_hole_m = r_inner_m - r_outer_m >= 0`** (bore wall opening `r_inner_m`), with a **soft quadratic ergonomic penalty** when `2 * r_outer_m > 0.0060 m` (`d_out > 6.0 mm`).

---

## 2. Simplified Parametric Geometry Specification

All body coordinates $x$ are measured from the **mouthpiece-to-body junction ($x = 0$)** toward the foot ($x = L_{\text{body}}$).

### A. Fixed Mouthpiece
- Use the calibrated cylindrical mouthpiece (`MouthpieceDN16V4`, `r_mouthpiece_m = 0.0065 m`, segment endpoint `0.035 m`, acoustic offset `l_mouth ≈ 0.062978 m`).
- **Not** part of the optimization genome.

### B. Main Body Bore (`TaperedBoreGeometry`, `delta_r >= 0` Non-Widening Parameterization)
Build `TaperedBoreGeometry(segments=...)` from **4 axial nodes** starting at `r_0 = r_mouthpiece_m` (`0.0065 m`):

1. **Junction (`x = 0.0`):** `r_0 = r_mouthpiece_m` (`0.0065 m` fixed).
2. **Segment 1 (`0.0 -> x_split_m`):** Linearly tapers from `r_0` to `r_split = r_0 - delta_r_1` (`delta_r_1 >= 0`).
   - `x_split_m` is derived directly from `L3` and `R1` during decoding:
     $$x_{\text{split}} = \text{round}\left(\frac{x_{L3} + x_{R1}}{2},\; 4\right)$$
3. **Segment 2 (`x_split_m -> L_body - L_endhole_m`):** Linearly tapers from `r_split` to `r_pre_end = r_split - delta_r_2` (`delta_r_2 >= 0`).
4. **Endhole Segment (`L_body - L_endhole_m -> L_body`):** Linearly tapers from `r_pre_end` to `r_end = r_pre_end - delta_r_3` (`delta_r_3 >= 0`).
   - `L_endhole_m` is fixed (`0.020 m` / `20.0 mm`).

**Guaranteed by Construction (No Non-Widening Penalty Needed):**
$$r_{\text{mouthpiece}} = r_0 \ge r_{\text{split}} \ge r_{\text{pre\_end}} \ge r_{\text{end}}$$
- `delta_r_i == 0` yields a **cylindrical** segment; `delta_r_i > 0` yields a **tapering (conical)** segment.
- Enforce only a smooth lower floor `r_end >= r_min_m` (`0.0040 m`) via continuous quadratic penalty.

### C. Toneholes (6 Holes, Fixed `wall_thickness_m`, Direct `r_inner_m` & `r_outer_m`, No Angles)
Use a single clean dataclass everywhere (delete `UndercutTonehole` completely):

```python
@dataclass(frozen=True)
class ConicalTonehole:
    label: str
    position_m: float
    r_outer_m: float         # Outer finger-side radius (OpenWInD radius_out)
    r_inner_m: float         # Inner bore-side radius (OpenWInD radius)
    wall_thickness_m: float  # Fixed constant chimney height (OpenWInD chimney)
```

- **OpenWInD `0.12.4` Mapping:** Pass `radius = hole.r_inner_m`, `radius_out = hole.r_outer_m`, and `chimney = hole.wall_thickness_m` directly to OpenWInD's side-hole / `InstrumentGeometry` builder.
- **Geometric Bore-Fit Constraint:** Ensure `r_inner_m <= 0.9 * r_bore_at_hole` via smooth repair or continuous quadratic penalty.
- **Ergonomic Soft Penalty (`2 * r_outer_m > 6.0 mm`):**
  - Keep hard bounds on `r_outer_m` in `[0.00225, 0.0040] m` (`4.5–8.0 mm` outer diameter), and apply a smooth, rank-preserving **quadratic penalty** above `target_max_d_out_m = 0.0060 m`:
    ```python
    excess_mm = np.maximum(0.0, (2.0 * r_outer_m - target_max_d_out_m) * 1000.0)
    d_out_penalty = d_out_penalty_weight * float(np.sum(excess_mm ** 2))
    ```
  - Default: `target_max_d_out_m = 0.0060`, `d_out_penalty_weight = 5.0`.

---

## 3. Single Canonical Genome Layout (22 Parameters)

| Index | Parameter | Count | Bounds / Grid Resolution | Notes |
| :--- | :--- | :---: | :--- | :--- |
| `0` | `L_body` | 1 | `[0.180, 0.260] m` (`0.1 mm`) | Total body length from junction |
| `1..3` | `delta_r_1, delta_r_2, delta_r_3` | 3 | `[0.0000, 0.0025] m` (`0.1 mm`) | Non-negative bore taper steps from `r_0 = 0.0065 m` |
| `4..9` | `x_1 .. x_6` (`L1..R3`) | 6 | Ordered, within-hand spacing $\ge 18.0\text{ mm}$, foot clearance $\ge 30.0\text{ mm}$ (`0.1 mm`) | Axial hole positions (`x_3 = L3`, `x_4 = R1` determine `x_split_m`) |
| `10..15` | `r_outer_1 .. r_outer_6` | 6 | `[0.00225, 0.0040] m` (`0.05 mm` = `0.1 mm` Ø) | Outer fingerhole radii (soft penalty above `0.0030 m` / `6.0 mm` Ø) |
| `16..21` | `delta_r_hole_1 .. delta_r_hole_6` | 6 | `[0.0000, 0.0020] m` (`0.05 mm` = `0.1 mm` Ø) | Inner radial flare `r_inner = r_outer + delta_r_hole` |

*(Total: **22 parameters**. `x_split_m = round(0.5 * (x_L3 + x_R1), 4)` is derived; `r_mouthpiece_m`, `L_endhole_m`, and `wall_thickness_m` are fixed config constants.)*

---

## 4. Clean-Up & Refactoring Checklist for Copilot

Execute this cleanup across `src/tin_whistle_openwind/`, `tests/`, and `notebooks/`:

1. **Delete Legacy Code & Compatibility Layers:**
   - Remove `UndercutTonehole`, all `schema 1` / `schema 2` genome definitions, legacy 32-gene/20-gene encoders/decoders, `bevel_deg` / `bevel_side` / `tan(bevel)` helpers, and any `if schema == ...` branching.
   - Remove unused Stage 3 angle-undercutting functions if superseded by the single-stage joint CMA-ES optimization.
   - Remove dead imports, dead helper functions, and outdated tests that only exercised removed schemas.
2. **Prune Unused Config Parameters:**
   - Simplify the CMA-ES / pipeline config dataclass so it **only** contains active parameters:
     - Optimization: `population_size`, `generations`, `max_evaluations`, `sigma` (default `0.2` on `[0, 1]` normalized space), `random_seed`, `workers`, `local_refinement_passes` (default `0` during CMA-ES, plus `1` final polish pass on `xbest`), `logbook_directory`.
     - Geometry & Penalties: `r_mouthpiece_m = 0.0065`, `r_min_m = 0.0040`, `L_endhole_m = 0.020`, `wall_thickness_m = 0.0027`, `min_hole_spacing_m = 0.018`, `min_foot_clearance_m = 0.030`, `target_max_d_out_m = 0.0060`, `d_out_penalty_weight = 5.0`.
     - Scoring: `include_second_register = True`, `q_reward_weight = 1.0`, `q_reward_scale = 40.0`, `root_relative_q = True`.
   - **Delete** `optimize_bevel`, `bevel_resolution_deg`, `max_bevel_deg`, `max_outer_diameter_m`, `minimum_wall_m`, `independent_hole_geometry`, `bore_radius_variation_fraction`, `optimize_endhole`, and any unused flags.
3. **Implement Lean `SimplifiedBoreGenome` (22 Parameters):**
   - Normalize all 22 parameters to `[0.0, 1.0]` (with `sigma0 = 0.2`) so CMA-ES learns the covariance matrix without scale distortion.
   - Enforce `r_end >= r_min_m`, hole ordering, within-hand spacing (`>= 18.0 mm`), `x_L3 < x_R1`, foot clearance (`>= 30.0 mm`), and `r_inner_m <= 0.9 * r_bore_at_hole` via **smooth repair** or **continuous quadratic penalties** (never flat `1e6` barriers).
   - Add `d_out_penalty` to the scalar cost.
   - After CMA-ES terminates, run **1 final `local_refinement` pass** to snap `xbest` onto the `0.1 mm` / `0.05 mm` manufacturing grid.
4. **Clean Logging (`data/cma-logbook/`) & CAD Export:**
   - Log the slim config, `x_split_m`, `d_out_penalty` separately from `initial_pitch_cost` / `final_pitch_cost` and `initial_q_reward` / `final_q_reward`, plus `(x, r)` bore nodes and `(x, r_outer_m, r_inner_m, wall_thickness_m)` hole tables (no angle columns).
5. **Lean Test Suite (`tests/`):**
   - Replace legacy genome tests with focused tests for the 22-parameter model:
     - Non-widening bore (`r_mouthpiece_m == r_0 >= r_split >= r_pre_end >= r_end >= r_min_m`).
     - Deterministic `x_split_m == round(0.5 * (x_L3 + x_R1), 4)` with `x_L3 < x_split_m < x_R1`.
     - `ConicalTonehole` invariants (`r_inner_m >= r_outer_m`, constant `wall_thickness_m`, no angle fields).
     - `d_out_penalty == 0.0` for `2 * r_outer_m <= 6.0 mm` and quadratic growth above `6.0 mm`.
     - Round-trip encode/decode consistency and clean OpenWInD `InstrumentGeometry` simulation.
