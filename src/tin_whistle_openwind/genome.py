"""Simplified 22-parameter bore and conical-tonehole genome."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import ConicalTonehole, TaperedBoreGeometry
from .optimizer import ACTIVE_HOLE_LABELS, ToneholeLayout

N_HOLES = 6
N_PARAMETERS = 22
L_BODY_INDEX = 0
DELTA_R_SLICE = slice(1, 4)
POSITION_SLICE = slice(4, 10)
R_OUTER_SLICE = slice(10, 16)
DELTA_R_HOLE_SLICE = slice(16, 22)

BODY_LENGTH_RANGE_M = (0.180, 0.260)
BORE_STEP_RANGE_M = (0.0, 0.0025)
POSITION_RANGE_M = (0.020, 0.230)
R_OUTER_RANGE_M = (0.00225, 0.0040)
HOLE_FLARE_RANGE_M = (0.0, 0.0020)
MAX_INNER_HOLE_RADIUS_M = 0.0040
LENGTH_RESOLUTION_M = 1e-4
RADIUS_RESOLUTION_M = 5e-5
BORE_FIT_FRACTION = 0.9
INTER_HAND_SPACING_M = 1e-3
CONSTRAINT_PENALTY_WEIGHT = 5.0  # per squared millimeter of violation

LOWER = np.r_[
    BODY_LENGTH_RANGE_M[0], [BORE_STEP_RANGE_M[0]] * 3, [POSITION_RANGE_M[0]] * N_HOLES,
    [R_OUTER_RANGE_M[0]] * N_HOLES, [HOLE_FLARE_RANGE_M[0]] * N_HOLES,
]
UPPER = np.r_[
    BODY_LENGTH_RANGE_M[1], [BORE_STEP_RANGE_M[1]] * 3, [POSITION_RANGE_M[1]] * N_HOLES,
    [R_OUTER_RANGE_M[1]] * N_HOLES, [HOLE_FLARE_RANGE_M[1]] * N_HOLES,
]
RESOLUTION = np.r_[
    [LENGTH_RESOLUTION_M] * 10, [RADIUS_RESOLUTION_M] * 12,
]
PARAMETER_NAMES: tuple[str, ...] = (
    "L_body",
    *(f"delta_r_{i}" for i in range(1, 4)),
    *(f"x_{i}" for i in range(1, N_HOLES + 1)),
    *(f"r_outer_{i}" for i in range(1, N_HOLES + 1)),
    *(f"delta_r_hole_{i}" for i in range(1, N_HOLES + 1)),
)


@dataclass(frozen=True)
class DecodedGeometry:
    """Physical geometry of one genome, with its soft constraint penalties."""

    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    x_split_m: float
    d_out_penalty: float
    geometry_penalty: float  # bore floor and bore-fit penalties, excluding `d_out_penalty`


class SimplifiedBoreGenome:
    """Normalized `[0, 1]^22` genome for a 3-segment non-widening bore with six conical holes."""

    def __init__(
        self,
        *,
        r_mouthpiece_m: float = 0.0065,
        r_min_m: float = 0.0040,
        l_endhole_m: float = 0.020,
        wall_thickness_m: float = 0.0027,
        min_hole_spacing_m: float = 0.018,
        min_foot_clearance_m: float = 0.030,
        target_max_d_out_m: float = 0.0060,
        d_out_penalty_weight: float = 5.0,
    ) -> None:
        self.r_mouthpiece_m = r_mouthpiece_m
        self.r_min_m = r_min_m
        self.l_endhole_m = l_endhole_m
        self.wall_thickness_m = wall_thickness_m
        self.min_hole_spacing_m = min_hole_spacing_m
        self.min_foot_clearance_m = min_foot_clearance_m
        self.target_max_d_out_m = target_max_d_out_m
        self.d_out_penalty_weight = d_out_penalty_weight
        self._gaps = np.array([
            min_hole_spacing_m, min_hole_spacing_m, INTER_HAND_SPACING_M,
            min_hole_spacing_m, min_hole_spacing_m,
        ])

    @staticmethod
    def physical(vector: np.ndarray) -> np.ndarray:
        return LOWER + np.clip(np.asarray(vector, dtype=float), 0.0, 1.0) * (UPPER - LOWER)

    @staticmethod
    def normalize(physical: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(physical, dtype=float) - LOWER) / (UPPER - LOWER), 0.0, 1.0)

    def _repair_physical(self, physical: np.ndarray) -> np.ndarray:
        physical = np.clip(physical, LOWER, UPPER)
        physical = np.round(physical / RESOLUTION) * RESOLUTION
        positions = np.sort(physical[POSITION_SLICE])
        for index in range(1, N_HOLES):
            positions[index] = max(positions[index], positions[index - 1] + self._gaps[index - 1])
        positions[-1] = min(
            positions[-1], physical[L_BODY_INDEX] - self.min_foot_clearance_m
        )
        for index in range(N_HOLES - 2, -1, -1):
            positions[index] = min(positions[index], positions[index + 1] - self._gaps[index])
        physical[POSITION_SLICE] = np.round(positions / LENGTH_RESOLUTION_M) * LENGTH_RESOLUTION_M
        return physical

    def repair(self, vector: np.ndarray) -> np.ndarray:
        """Snap to the manufacturing grid and enforce hole order, spacing and foot clearance."""
        return self.normalize(self._repair_physical(self.physical(vector)))

    def x_split_m(self, physical: np.ndarray) -> float:
        positions = physical[POSITION_SLICE]
        return round(0.5 * (positions[2] + positions[3]), 4)

    def decode(self, vector: np.ndarray) -> DecodedGeometry:
        physical = self._repair_physical(self.physical(vector))
        length = float(physical[L_BODY_INDEX])
        steps = physical[DELTA_R_SLICE]
        raw_radii = self.r_mouthpiece_m - np.cumsum(steps)
        floor = self.r_min_m
        r_split, r_pre_end, r_end = np.maximum(raw_radii, floor)
        x_split = self.x_split_m(physical)
        bore = TaperedBoreGeometry(
            "simplified",
            [
                (0.0, self.r_mouthpiece_m),
                (x_split, float(r_split)),
                (length - self.l_endhole_m, float(r_pre_end)),
                (length, float(r_end)),
            ],
        )
        positions = physical[POSITION_SLICE]
        r_outer = physical[R_OUTER_SLICE]
        r_inner = np.minimum(
            r_outer + physical[DELTA_R_HOLE_SLICE], MAX_INNER_HOLE_RADIUS_M
        )
        layout = ToneholeLayout([
            ConicalTonehole(
                label, float(x), float(outer), float(inner), self.wall_thickness_m
            )
            for label, x, outer, inner in zip(ACTIVE_HOLE_LABELS, positions, r_outer, r_inner)
        ])
        d_out_penalty = self.d_out_penalty(r_outer)
        bore_radii = np.interp(
            positions, [point[0] for point in bore.segments], [point[1] for point in bore.segments]
        )
        fit_excess_mm = np.maximum(0.0, (r_inner - BORE_FIT_FRACTION * bore_radii) * 1000.0)
        end_excess_mm = max(0.0, (self.r_min_m - raw_radii[-1]) * 1000.0)
        geometry_penalty = CONSTRAINT_PENALTY_WEIGHT * float(
            np.sum(fit_excess_mm ** 2) + end_excess_mm ** 2
        )
        return DecodedGeometry(bore, layout, x_split, d_out_penalty, geometry_penalty)

    def d_out_penalty(self, r_outer_m: np.ndarray) -> float:
        excess_mm = np.maximum(
            0.0, (2.0 * np.asarray(r_outer_m) - self.target_max_d_out_m) * 1000.0
        )
        return float(self.d_out_penalty_weight * np.sum(excess_mm ** 2))

    def encode(
        self,
        body_length_m: float,
        bore_steps_m: np.ndarray,
        positions_m: np.ndarray,
        r_outer_m: np.ndarray,
        r_inner_m: np.ndarray,
    ) -> np.ndarray:
        """Normalized, repaired vector from physical parameters."""
        physical = np.r_[
            body_length_m, bore_steps_m, positions_m, r_outer_m,
            np.asarray(r_inner_m) - np.asarray(r_outer_m),
        ]
        return self.repair(self.normalize(physical))

    def default_vector(self, body_length_m: float) -> np.ndarray:
        """A cylindrical-bore starting point with evenly proportioned small holes."""
        length = float(np.clip(body_length_m, *BODY_LENGTH_RANGE_M))
        fractions = np.array([0.34, 0.43, 0.52, 0.60, 0.70, 0.80])
        return self.encode(
            length, np.zeros(3), fractions * length,
            np.full(N_HOLES, 0.0028), np.full(N_HOLES, 0.0033),
        )

    def from_geometry(self, bore: TaperedBoreGeometry, layout: ToneholeLayout) -> np.ndarray:
        """Project an existing bore and layout onto the genome."""
        radii = np.interp(
            [0.0, 0.5 * bore.length_m, bore.length_m],
            [point[0] for point in bore.segments], [point[1] for point in bore.segments],
        )
        steps = np.maximum(-np.diff(np.r_[self.r_mouthpiece_m, radii]), 0.0)
        return self.encode(
            bore.length_m, steps, layout.positions_m,
            [hole.r_outer_m for hole in layout.holes],
            [hole.r_inner_m for hole in layout.holes],
        )
