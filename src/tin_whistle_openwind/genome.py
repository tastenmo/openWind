"""Normalized genome codec for tapered-bore whistle designs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .geometry import ConicalTonehole, TaperedBoreGeometry
from .optimizer import ACTIVE_HOLE_LABELS, ToneholeLayout

N_HOLES = 6
N_PARAMETERS = 34
BODY_LENGTH_RANGE_M = (0.180, 0.260)
POSITION_MIN_M = 0.020
END_MARGIN_M = 0.030
DEFAULT_BORE_FLOOR_M = 0.0040
DEFAULT_BORE_CEILING_M = 0.0075
R_OUTER_RANGE_M = (0.00225, 0.0040)
MAX_INNER_HOLE_RADIUS_M = 0.0040
CHIMNEY_HEIGHT_RANGE_M = (0.0015, 0.0035)
LENGTH_RESOLUTION_M = 1e-4
RADIUS_RESOLUTION_M = 5e-5
BORE_FIT_FRACTION = 0.9
INTER_HAND_SPACING_M = 1e-3
CONSTRAINT_PENALTY_WEIGHT = 0.0
GAP_WEIGHT_EPSILON = 1e-12

MIN_GAPS_M = np.array([0.018, 0.018, INTER_HAND_SPACING_M, 0.018, 0.018])
POSITION_RANGE_M = (POSITION_MIN_M, 0.230)
PARAMETER_NAMES: tuple[str, ...] = (
    "L_body", "r_split", "r_pre_end", "r_end",
    *(f"gap_weight_{i}" for i in range(1, N_HOLES + 1)),
    *(f"r_outer_{i}" for i in range(1, N_HOLES + 1)),
    *(f"inner_radius_fraction_{i}" for i in range(1, N_HOLES + 1)),
)


@dataclass(frozen=True)
class GenomeParameters:
    """Physical bore and tonehole parameters represented by the normalized genome."""

    body_length_m: float
    bore_radii_m: tuple[float, float, float]
    positions_m: tuple[float, ...]
    r_outer_m: tuple[float, ...]
    r_inner_m: tuple[float, ...]
    bore_hole_radii_m: tuple[float, ...] = (0.0065,) * N_HOLES
    wall_thicknesses_m: tuple[float, ...] = (0.0022,) * N_HOLES

    def as_dict(self) -> dict[str, float]:
        values = {
            "L_body": self.body_length_m,
            "r_split": self.bore_radii_m[0],
            "r_pre_end": self.bore_radii_m[1],
            "r_end": self.bore_radii_m[2],
        }
        values.update({
            f"x_{i}": value for i, value in enumerate(self.positions_m, start=1)
        })
        values.update({
            f"r_outer_{i}": value for i, value in enumerate(self.r_outer_m, start=1)
        })
        values.update({
            f"r_inner_{i}": value for i, value in enumerate(self.r_inner_m, start=1)
        })
        values.update({
            f"r_bore_hole_{i}": value for i, value in enumerate(self.bore_hole_radii_m, start=1)
        })
        values.update({
            f"wall_thickness_{i}": value for i, value in enumerate(self.wall_thicknesses_m, start=1)
        })
        return values


@dataclass(frozen=True)
class DecodedGeometry:
    """Geometry decoded from one genome, with its soft constraint penalties."""

    parameters: GenomeParameters
    bore: TaperedBoreGeometry
    layout: ToneholeLayout
    x_split_m: float
    d_out_penalty: float
    geometry_penalty: float


class SimplifiedBoreGenome:
    """Encode and decode a continuous `[0, 1]^22` genome."""

    def __init__(
        self,
        *,
        r_mouthpiece_m: float = 0.0065,
        r_min_m: float = DEFAULT_BORE_FLOOR_M,
        r_ceiling_m: float = DEFAULT_BORE_CEILING_M,
        l_endhole_m: float = 0.020,
        wall_thickness_m: float = 0.0027,
        min_hole_spacing_m: float = 0.018,
        min_foot_clearance_m: float = END_MARGIN_M,
        target_max_d_out_m: float = 0.0060,
        d_out_penalty_weight: float = 5.0,
    ) -> None:
        if not 0 < r_min_m < r_ceiling_m:
            raise ValueError("Bore radius limits must satisfy 0 < r_min_m < r_ceiling_m.")
        if min_hole_spacing_m <= 0 or min_foot_clearance_m <= 0:
            raise ValueError("Hole spacing and foot clearance must be positive.")
        if not 0 < GAP_WEIGHT_EPSILON < 1:
            raise ValueError("Gap weight epsilon must be between zero and one.")
        self.r_mouthpiece_m = float(r_mouthpiece_m)
        self.r_min_m = float(r_min_m)
        self.r_ceiling_m = float(r_ceiling_m)
        self.l_endhole_m = float(l_endhole_m)
        self.wall_thickness_m = float(wall_thickness_m)
        self.min_hole_spacing_m = float(min_hole_spacing_m)
        self.min_foot_clearance_m = float(min_foot_clearance_m)
        self.target_max_d_out_m = float(target_max_d_out_m)
        self.d_out_penalty_weight = float(d_out_penalty_weight)
        self.gaps_m = np.array([
            min_hole_spacing_m,
            min_hole_spacing_m,
            INTER_HAND_SPACING_M,
            min_hole_spacing_m,
            min_hole_spacing_m,
        ])
        if self._available_slack(BODY_LENGTH_RANGE_M[0]) <= 0:
            raise ValueError("The minimum body length cannot fit the configured hole gaps.")

    @staticmethod
    def repair(vector: np.ndarray) -> np.ndarray:
        """Clip normalized CMA samples; the encoding itself guarantees feasible holes."""
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (N_PARAMETERS,):
            raise ValueError(f"Genome must contain exactly {N_PARAMETERS} values.")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Genome values must be finite.")
        return np.clip(vector, 0.0, 1.0)

    def _available_slack(self, body_length_m: float) -> float:
        return (
            body_length_m - self.min_foot_clearance_m - POSITION_MIN_M
            - float(np.sum(self.gaps_m))
        )

    def parameters_from_genome(self, vector: np.ndarray) -> GenomeParameters:
        """Decode genes to physical design parameters without grid snapping."""
        u = self.repair(vector)
        body_length_m = BODY_LENGTH_RANGE_M[0] + u[0] * (
            BODY_LENGTH_RANGE_M[1] - BODY_LENGTH_RANGE_M[0]
        )
        bore_radii = self.r_min_m + u[1:4] * (self.r_ceiling_m - self.r_min_m)

        slack = self._available_slack(float(body_length_m))
        if slack <= 0:
            raise ValueError("Body length leaves no slack for the configured hole gaps.")
        weights = np.r_[u[4:10], GAP_WEIGHT_EPSILON]
        weights /= np.sum(weights)
        slack_parts = slack * weights
        positions = [POSITION_MIN_M + slack_parts[0]]
        for index in range(1, N_HOLES):
            positions.append(
                positions[-1] + self.gaps_m[index - 1] + slack_parts[index]
            )

        r_outer = R_OUTER_RANGE_M[0] + u[10:16] * (
            R_OUTER_RANGE_M[1] - R_OUTER_RANGE_M[0]
        )
        r_inner = r_outer + u[16:22] * (MAX_INNER_HOLE_RADIUS_M - r_outer)
        bore_hole_radii = self.r_min_m + u[22:28] * (
            self.r_ceiling_m - self.r_min_m
        )
        wall_thicknesses = CHIMNEY_HEIGHT_RANGE_M[0] + u[28:34] * (
            CHIMNEY_HEIGHT_RANGE_M[1] - CHIMNEY_HEIGHT_RANGE_M[0]
        )
        return GenomeParameters(
            body_length_m=float(body_length_m),
            bore_radii_m=tuple(float(value) for value in bore_radii),
            positions_m=tuple(float(value) for value in positions),
            r_outer_m=tuple(float(value) for value in r_outer),
            r_inner_m=tuple(float(value) for value in r_inner),
            bore_hole_radii_m=tuple(float(value) for value in bore_hole_radii),
            wall_thicknesses_m=tuple(float(value) for value in wall_thicknesses),
        )

    def encode_genome(self, parameters: GenomeParameters) -> np.ndarray:
        """Encode a feasible physical design as normalized genes."""
        self._validate_parameters(parameters)
        u = np.zeros(N_PARAMETERS, dtype=float)
        u[0] = (
            parameters.body_length_m - BODY_LENGTH_RANGE_M[0]
        ) / (BODY_LENGTH_RANGE_M[1] - BODY_LENGTH_RANGE_M[0])
        u[1:4] = (
            np.asarray(parameters.bore_radii_m) - self.r_min_m
        ) / (self.r_ceiling_m - self.r_min_m)

        slack = self._available_slack(parameters.body_length_m)
        extra = np.empty(N_HOLES + 1, dtype=float)
        extra[0] = parameters.positions_m[0] - POSITION_MIN_M
        for index in range(1, N_HOLES):
            extra[index] = (
                parameters.positions_m[index] - parameters.positions_m[index - 1]
                - self.gaps_m[index - 1]
            )
        end_limit = parameters.body_length_m - self.min_foot_clearance_m
        extra[-1] = end_limit - parameters.positions_m[-1]
        tolerance = 1e-10
        if np.any(extra < -tolerance) or not np.isclose(np.sum(extra), slack, atol=tolerance):
            raise ValueError("Seed positions do not fit the configured minimum gaps and margins.")
        extra = np.maximum(extra, 0.0)
        if extra[-1] <= 0:
            raise ValueError("The final hole must leave positive slack before the foot-clearance limit.")
        u[4:10] = GAP_WEIGHT_EPSILON * extra[:-1] / extra[-1]
        if np.any(u[4:10] > 1.0 + 1e-9):
            raise ValueError("Seed position gaps are outside the representable normalized range.")
        u[4:10] = np.clip(u[4:10], 0.0, 1.0)

        u[10:16] = (
            np.asarray(parameters.r_outer_m) - R_OUTER_RANGE_M[0]
        ) / (R_OUTER_RANGE_M[1] - R_OUTER_RANGE_M[0])
        outer = np.asarray(parameters.r_outer_m)
        inner = np.asarray(parameters.r_inner_m)
        denominator = MAX_INNER_HOLE_RADIUS_M - outer
        u[16:22] = np.divide(
            inner - outer,
            denominator,
            out=np.zeros(N_HOLES, dtype=float),
            where=denominator > 0,
        )
        u[22:28] = (
            np.asarray(parameters.bore_hole_radii_m) - self.r_min_m
        ) / (self.r_ceiling_m - self.r_min_m)
        u[28:34] = (
            np.asarray(parameters.wall_thicknesses_m) - CHIMNEY_HEIGHT_RANGE_M[0]
        ) / (CHIMNEY_HEIGHT_RANGE_M[1] - CHIMNEY_HEIGHT_RANGE_M[0])
        return self.repair(u)

    def geometry_from_parameters(self, parameters: GenomeParameters) -> DecodedGeometry:
        """Construct OpenWInD bore/tonehole objects from validated physical parameters."""
        self._validate_parameters(parameters)
        length = parameters.body_length_m
        x_split = 0.5 * (parameters.positions_m[2] + parameters.positions_m[3])
        r_split, r_pre_end, r_end = parameters.bore_radii_m
        bore_segments = [(0.0, self.r_mouthpiece_m)]
        bore_segments.extend(
            (position, hole_bore_radius)
            for position, hole_bore_radius in zip(
                parameters.positions_m, parameters.bore_hole_radii_m
            )
        )
        bore_segments.extend([
            (length - self.l_endhole_m, r_pre_end),
            (length, r_end),
        ])
        bore = TaperedBoreGeometry("simplified", bore_segments)
        layout = ToneholeLayout([
            ConicalTonehole(
                label, position, outer, inner, wall_thickness
            )
            for label, position, outer, inner, wall_thickness in zip(
                ACTIVE_HOLE_LABELS,
                parameters.positions_m,
                parameters.r_outer_m,
                parameters.r_inner_m,
                parameters.wall_thicknesses_m,
            )
        ])
        return DecodedGeometry(
            parameters=parameters,
            bore=bore,
            layout=layout,
            x_split_m=x_split,
            d_out_penalty=self.d_out_penalty(parameters.r_outer_m),
            geometry_penalty=0.0,
        )

    def decode_genome(self, vector: np.ndarray) -> DecodedGeometry:
        return self.geometry_from_parameters(self.parameters_from_genome(vector))

    def parameters_from_geometry(
        self, bore: TaperedBoreGeometry, layout: ToneholeLayout
    ) -> GenomeParameters:
        """Project an OpenWInD seed onto the codec's three-radius bore representation."""
        if len(layout.holes) != N_HOLES:
            raise ValueError("A six-hole whistle layout is required.")
        x_split = 0.5 * (layout.holes[2].position_m + layout.holes[3].position_m)
        sample_positions = (x_split, bore.length_m - self.l_endhole_m, bore.length_m)
        bore_positions = [point[0] for point in bore.segments]
        bore_values = [point[1] for point in bore.segments]
        radii = tuple(float(value) for value in np.interp(
            sample_positions, bore_positions, bore_values
        ))
        hole_positions = tuple(float(hole.position_m) for hole in layout.holes)
        bore_hole_radii = tuple(float(value) for value in np.interp(
            hole_positions, bore_positions, bore_values
        ))
        return GenomeParameters(
            body_length_m=float(bore.length_m),
            bore_radii_m=radii,
            positions_m=hole_positions,
            r_outer_m=tuple(float(hole.r_outer_m) for hole in layout.holes),
            r_inner_m=tuple(float(hole.r_inner_m) for hole in layout.holes),
            bore_hole_radii_m=bore_hole_radii,
            wall_thicknesses_m=tuple(float(hole.wall_thickness_m) for hole in layout.holes),
        )

    def from_geometry(self, bore: TaperedBoreGeometry, layout: ToneholeLayout) -> np.ndarray:
        return self.encode_genome(self.parameters_from_geometry(bore, layout))

    def default_vector(self, body_length_m: float) -> np.ndarray:
        length = float(np.clip(body_length_m, *BODY_LENGTH_RANGE_M))
        gap_weights = np.full(N_HOLES, GAP_WEIGHT_EPSILON)
        parameters = GenomeParameters(
            body_length_m=length,
            bore_radii_m=(self.r_mouthpiece_m,) * 3,
            positions_m=tuple(self._positions_from_weights(length, gap_weights)),
            r_outer_m=(0.0028,) * N_HOLES,
            r_inner_m=(0.0033,) * N_HOLES,
            bore_hole_radii_m=(self.r_mouthpiece_m,) * N_HOLES,
            wall_thicknesses_m=(0.0022,) * N_HOLES,
        )
        return self.encode_genome(parameters)

    def _positions_from_weights(self, length: float, genes: np.ndarray) -> list[float]:
        slack = self._available_slack(length)
        weights = np.r_[genes, GAP_WEIGHT_EPSILON]
        weights /= np.sum(weights)
        extras = slack * weights
        positions = [POSITION_MIN_M + extras[0]]
        for index in range(1, N_HOLES):
            positions.append(positions[-1] + self.gaps_m[index - 1] + extras[index])
        return positions

    def d_out_penalty(self, r_outer_m: np.ndarray) -> float:
        excess_mm = np.maximum(
            0.0, (2.0 * np.asarray(r_outer_m) - self.target_max_d_out_m) * 1000.0
        )
        return float(self.d_out_penalty_weight * np.sum(excess_mm ** 2))

    def _validate_parameters(self, parameters: GenomeParameters) -> None:
        if not BODY_LENGTH_RANGE_M[0] <= parameters.body_length_m <= BODY_LENGTH_RANGE_M[1]:
            raise ValueError("Body length is outside the genome bounds.")
        if len(parameters.bore_radii_m) != 3 or len(parameters.positions_m) != N_HOLES:
            raise ValueError("Genome parameters must contain three bore radii and six positions.")
        if len(parameters.r_outer_m) != N_HOLES or len(parameters.r_inner_m) != N_HOLES:
            raise ValueError("Genome parameters must contain six inner and outer hole radii.")
        if len(parameters.bore_hole_radii_m) != N_HOLES:
            raise ValueError("Genome parameters must contain six hole-position bore radii.")
        if len(parameters.wall_thicknesses_m) != N_HOLES:
            raise ValueError("Genome parameters must contain six chimney heights.")
        bore_radii = np.asarray(parameters.bore_radii_m)
        positions = np.asarray(parameters.positions_m)
        outer = np.asarray(parameters.r_outer_m)
        inner = np.asarray(parameters.r_inner_m)
        bore_hole_radii = np.asarray(parameters.bore_hole_radii_m)
        wall_thicknesses = np.asarray(parameters.wall_thicknesses_m)
        if not all(np.all(np.isfinite(values)) for values in (
            bore_radii, positions, outer, inner, bore_hole_radii, wall_thicknesses
        )):
            raise ValueError("Genome parameters must be finite.")
        if np.any((bore_radii < self.r_min_m) | (bore_radii > self.r_ceiling_m)):
            raise ValueError("Bore radii are outside the configured bounds.")
        if np.any((bore_hole_radii < self.r_min_m) | (bore_hole_radii > self.r_ceiling_m)):
            raise ValueError("Hole-position bore radii are outside the configured bounds.")
        if np.any((wall_thicknesses < CHIMNEY_HEIGHT_RANGE_M[0]) | (wall_thicknesses > CHIMNEY_HEIGHT_RANGE_M[1])):
            raise ValueError("Chimney heights are outside the configured bounds.")
        if np.any((outer < R_OUTER_RANGE_M[0]) | (outer > R_OUTER_RANGE_M[1])):
            raise ValueError("Outer hole radii are outside the genome bounds.")
        if np.any((inner < outer) | (inner > MAX_INNER_HOLE_RADIUS_M)):
            raise ValueError("Inner hole radii must be between their outer radii and 4 mm.")
        if np.any(np.diff(positions) < self.gaps_m - 1e-12):
            raise ValueError("Tonehole positions violate ordering or minimum spacing.")
        if positions[0] < POSITION_MIN_M - 1e-12:
            raise ValueError("The first tonehole is before the minimum position.")
        if positions[-1] > parameters.body_length_m - self.min_foot_clearance_m + 1e-12:
            raise ValueError("The final tonehole violates the foot clearance.")
        if self._available_slack(parameters.body_length_m) <= 0:
            raise ValueError("Body length leaves no slack for the configured hole gaps.")


def decode_genome(
    vector: np.ndarray, codec: SimplifiedBoreGenome | None = None
) -> DecodedGeometry:
    """Decode a normalized genome using the supplied codec or default geometry limits."""
    return (codec or SimplifiedBoreGenome()).decode_genome(vector)


def encode_genome(
    parameters: (
        GenomeParameters
        | DecodedGeometry
        | tuple[TaperedBoreGeometry, ToneholeLayout]
    ),
    codec: SimplifiedBoreGenome | None = None,
) -> np.ndarray:
    """Encode parameters, decoded geometry, or an OpenWInD bore/layout seed."""
    codec = codec or SimplifiedBoreGenome()
    if isinstance(parameters, DecodedGeometry):
        parameters = parameters.parameters
    elif isinstance(parameters, tuple):
        parameters = codec.parameters_from_geometry(*parameters)
    return codec.encode_genome(parameters)


def snap_geometry_to_grid(
    parameters: GenomeParameters,
    codec: SimplifiedBoreGenome | None = None,
) -> GenomeParameters:
    """Snap final geometry to the manufacturing grid while preserving feasibility."""
    codec = codec or SimplifiedBoreGenome()
    length = float(np.clip(
        np.round(parameters.body_length_m / LENGTH_RESOLUTION_M) * LENGTH_RESOLUTION_M,
        *BODY_LENGTH_RANGE_M,
    ))
    bore_radii = tuple(float(np.clip(
        np.round(radius / LENGTH_RESOLUTION_M) * LENGTH_RESOLUTION_M,
        codec.r_min_m,
        codec.r_ceiling_m,
    )) for radius in parameters.bore_radii_m)
    outer = np.clip(
        np.round(np.asarray(parameters.r_outer_m) / RADIUS_RESOLUTION_M) * RADIUS_RESOLUTION_M,
        *R_OUTER_RANGE_M,
    )
    inner = np.clip(
        np.round(np.asarray(parameters.r_inner_m) / RADIUS_RESOLUTION_M) * RADIUS_RESOLUTION_M,
        outer,
        MAX_INNER_HOLE_RADIUS_M,
    )
    bore_hole_radii = tuple(float(np.clip(
        np.round(radius / LENGTH_RESOLUTION_M) * LENGTH_RESOLUTION_M,
        codec.r_min_m,
        codec.r_ceiling_m,
    )) for radius in parameters.bore_hole_radii_m)
    wall_thicknesses = tuple(float(np.clip(
        np.round(thickness / LENGTH_RESOLUTION_M) * LENGTH_RESOLUTION_M,
        *CHIMNEY_HEIGHT_RANGE_M,
    )) for thickness in parameters.wall_thicknesses_m)

    min_position = int(round(POSITION_MIN_M / LENGTH_RESOLUTION_M))
    max_position = int(round(
        (length - codec.min_foot_clearance_m) / LENGTH_RESOLUTION_M
    ))
    gap_units = np.rint(codec.gaps_m / LENGTH_RESOLUTION_M).astype(int)
    offsets = np.r_[0, np.cumsum(gap_units)]
    upper_base = max_position - int(offsets[-1]) - 1
    lower_base = min_position
    if lower_base > upper_base:
        raise ValueError("No feasible tonehole layout remains after snapping.")
    desired = np.rint(np.asarray(parameters.positions_m) / LENGTH_RESOLUTION_M).astype(int)
    base_positions = desired - offsets
    base_positions = np.maximum.accumulate(
        np.clip(base_positions, lower_base, upper_base)
    )
    snapped_positions = tuple(
        float(value * LENGTH_RESOLUTION_M)
        for value in (base_positions + offsets)
    )
    snapped = GenomeParameters(
        body_length_m=length,
        bore_radii_m=bore_radii,
        positions_m=snapped_positions,
        r_outer_m=tuple(float(value) for value in outer),
        r_inner_m=tuple(float(value) for value in inner),
        bore_hole_radii_m=bore_hole_radii,
        wall_thicknesses_m=wall_thicknesses,
    )
    codec._validate_parameters(snapped)
    return snapped


def parameters_from_geometry(
    bore: TaperedBoreGeometry,
    layout: ToneholeLayout,
    codec: SimplifiedBoreGenome | None = None,
) -> GenomeParameters:
    """Extract the codec's physical parameters from an OpenWInD seed geometry."""
    return (codec or SimplifiedBoreGenome()).parameters_from_geometry(bore, layout)
