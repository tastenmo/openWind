"""Pitch/Q scoring of simplified-genome candidates with OpenWInD."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .genome import GenomeParameters, SimplifiedBoreGenome
from .geometry import DEFAULT_TEMPERATURE, MouthpieceGeometry, WhistleGeometryFactory
from .keys import WhistleKeyConfig
from .optimizer import OpenWInDToneholeModel
from .resonances import resonance_peak_rows
from .tuning import SECOND_REGISTER_FINGERINGS, TuningProfile, generate_key_frequencies

if TYPE_CHECKING:
    from .cma_optimizer import CMAAlgorithmConfig

MISSING_RESONANCE_COST_CENTS = 1200.0
ROOT_ERROR_WEIGHT = 10.0


def _normalized_note_weights(notes: Sequence[str], root_weight: float) -> dict[str, float]:
    if not notes:
        raise ValueError("At least one note is required.")
    register_weights = {"Degree_1": 0.6, "Octave_Degree_1": 0.4}
    roots = {
        note: "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
        for note in notes
    }
    note_weights = {note: root_weight if note == roots[note] else 1.0 for note in notes}
    totals = {
        root: sum(note_weights[note] for note in notes if roots[note] == root)
        for root in set(roots.values())
    }
    register_total = sum(register_weights[root] for root in totals)
    return {
        note: float(
            register_weights[roots[note]] / register_total
            * note_weights[note] / totals[roots[note]]
        )
        for note in notes
    }


def normalized_pitch_costs(errors: dict[str, float]) -> dict[str, float]:
    """Per-note weighted mean squared costs, with 60/40 registers and 10x roots."""
    weights = _normalized_note_weights(list(errors), ROOT_ERROR_WEIGHT)
    return {note: float(weights[note] * error ** 2) for note, error in errors.items()}


def normalized_q_rewards(
    q_factors: dict[str, float | None], *, weight: float = 1.0, scale: float = 40.0,
) -> dict[str, float]:
    """Bounded higher-Q rewards, with equal notes within 60/40 registers."""
    if not np.isfinite(weight) or weight < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Q reward weight must be nonnegative and scale must be positive.")
    weights = _normalized_note_weights(list(q_factors), 1.0)
    rewards = {}
    for note, q in q_factors.items():
        if q is not None and (not np.isfinite(q) or q <= 0):
            raise ValueError("Resolved Q must be finite and positive.")
        rewards[note] = 0.0 if q is None else float(
            weight * weights[note] * (1.0 / (1.0 + scale / q))
        )
    return rewards


@dataclass
class CandidateScore:
    vector: np.ndarray
    cost: float
    pitch_cost: float
    q_reward: float
    d_out_penalty: float
    geometry_penalty: float
    errors: dict[str, float] = field(default_factory=dict)
    relative_errors: dict[str, float] = field(default_factory=dict)
    q_factors: dict[str, float | None] = field(default_factory=dict)
    pitch_cost_oct1: float = 0.0
    pitch_cost_oct2: float = 0.0
    q_min: float | None = None


def vector_key(vector: np.ndarray) -> tuple[float, ...]:
    return tuple(float(value) for value in vector)


class GeometryScorer:
    """Score normalized genomes; results are cached by exact (repaired) vector."""

    def __init__(
        self,
        key_config: WhistleKeyConfig,
        tuning: TuningProfile,
        mouthpiece: MouthpieceGeometry | None,
        config: "CMAAlgorithmConfig",
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self.key_config = key_config
        self.tuning = tuning
        self.mouthpiece = mouthpiece
        self.config = config
        self.temperature = temperature
        self.genome = SimplifiedBoreGenome(
            r_mouthpiece_m=config.r_mouthpiece_m, r_min_m=config.r_min_m,
            r_ceiling_m=config.r_ceiling_m,
            l_endhole_m=config.l_endhole_m, wall_thickness_m=config.wall_thickness_m,
            min_hole_spacing_m=config.min_hole_spacing_m,
            min_foot_clearance_m=config.min_foot_clearance_m,
            target_max_d_out_m=config.target_max_d_out_m,
            d_out_penalty_weight=config.d_out_penalty_weight,
        )
        self.evaluations = 0
        self.cache: dict[tuple[float, ...], CandidateScore] = {}

    def _target_hz(self, note: str, base_targets: dict[str, float]) -> tuple[str, float]:
        fingering = SECOND_REGISTER_FINGERINGS.get(note, note)
        target = self.tuning.get_target_frequency(fingering, base_targets[fingering])
        if note in SECOND_REGISTER_FINGERINGS and note != "Octave_Degree_1":
            target *= 2.0
        elif note == "Octave_Degree_1":
            target = self.tuning.get_target_frequency(note, base_targets[note])
        return fingering, target

    def score(self, vector: np.ndarray, notes: Sequence[str]) -> CandidateScore:
        """Simulate one continuous genome; snapping is reserved for final designs."""
        decoded = self.genome.decode_genome(vector)
        return self._simulate(vector, notes, decoded)

    def score_parameters(
        self, parameters: GenomeParameters, notes: Sequence[str]
    ) -> CandidateScore:
        """Simulate a physical design, typically after final grid snapping."""
        decoded = self.genome.geometry_from_parameters(parameters)
        return self._simulate(np.zeros(22, dtype=float), notes, decoded)

    def _simulate(self, vector, notes, decoded) -> CandidateScore:
        acoustic_bore = decoded.bore
        if self.mouthpiece is not None:
            acoustic_bore = WhistleGeometryFactory(
                temperature=self.temperature
            ).create_tapered_instrument(self.mouthpiece, decoded.bore)
        model = OpenWInDToneholeModel(
            acoustic_bore, decoded.layout, self.temperature,
            hole_position_offset_m=self.mouthpiece.l_mouth if self.mouthpiece else 0.0,
        )
        base_targets = generate_key_frequencies(self.key_config, "12-TET")
        requested = list(dict.fromkeys(notes))
        if self.config.root_relative_q:
            for note in notes:
                root = "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
                if root not in requested:
                    requested.append(root)

        errors: dict[str, float] = {}
        q_factors: dict[str, float | None] = {}
        missing: set[str] = set()

        fingering_targets: dict[str, list[tuple[str, float]]] = {}
        for note in requested:
            fingering, target = self._target_hz(note, base_targets)
            fingering_targets.setdefault(fingering, []).append((note, target))

        fingering_peaks: dict[str, list[dict[str, object]]] = {}
        for fingering, note_targets in fingering_targets.items():
            targets = [target for _, target in note_targets]
            f_min = 0.75 * min(targets)
            f_max = 1.25 * max(targets)
            if any(note in SECOND_REGISTER_FINGERINGS for note, _ in note_targets):
                f_max = 1.2 * max(targets)
            response = model.response(
                fingering,
                min(targets),
                f_min=f_min,
                f_max=f_max,
                n_points=self.config.openwind_points,
            )
            fingering_peaks[fingering] = resonance_peak_rows(
                response.frequencies_hz, response.impedance, "Y"
            )

        for note in requested:
            fingering, target = self._target_hz(note, base_targets)
            rows = fingering_peaks[fingering]
            peak = min(rows, key=lambda row: abs(float(row["Peak (Hz)"]) - target)) if rows else None
            if peak is None:
                errors[note] = MISSING_RESONANCE_COST_CENTS
                q_factors[note] = None
                missing.add(note)
                continue
            peak_frequency = float(peak["Peak (Hz)"])
            errors[note] = float(1200.0 * np.log2(peak_frequency / target))
            q = peak["Q"]
            q_factors[note] = float(q) if q is not None else None

        relative_errors: dict[str, float] = {}
        for note in notes:
            root = "Octave_Degree_1" if note in SECOND_REGISTER_FINGERINGS else "Degree_1"
            if not self.config.root_relative_q or note == root:
                error = errors[note]
            elif note in missing or root in missing:
                error = MISSING_RESONANCE_COST_CENTS
            else:
                error = errors[note] - errors[root]
            relative_errors[note] = error
        lower_notes = [
            note for note in notes if note not in SECOND_REGISTER_FINGERINGS
        ]
        upper_notes = [
            note for note in notes if note in SECOND_REGISTER_FINGERINGS
        ]
        pitch_cost_oct1 = float(sum(
            normalized_pitch_costs(
                {note: relative_errors[note] for note in lower_notes}
            ).values()
        )) if lower_notes else 0.0
        pitch_cost_oct2 = float(sum(
            normalized_pitch_costs(
                {note: relative_errors[note] for note in upper_notes}
            ).values()
        )) if upper_notes else 0.0
        register_weight_sum = (0.6 if lower_notes else 0.0) + (
            0.4 if upper_notes else 0.0
        )
        pitch_cost = (
            (0.6 * pitch_cost_oct1 if lower_notes else 0.0)
            + (0.4 * pitch_cost_oct2 if upper_notes else 0.0)
        ) / register_weight_sum
        q_reward = float(sum(normalized_q_rewards(
            {note: q_factors[note] for note in notes},
            weight=self.config.q_reward_weight, scale=self.config.q_reward_scale,
        ).values()))
        cost = pitch_cost + decoded.d_out_penalty - q_reward
        if not np.isfinite(cost):
            raise ValueError("Non-finite tuning cost.")
        resolved_q = [q for q in q_factors.values() if q is not None]
        return CandidateScore(
            vector.copy(), cost, pitch_cost, q_reward, decoded.d_out_penalty,
            decoded.geometry_penalty, {note: errors[note] for note in notes},
            relative_errors, {note: q_factors[note] for note in notes},
            pitch_cost_oct1, pitch_cost_oct2, min(resolved_q) if resolved_q else None,
        )

    def evaluate(self, vector: np.ndarray, notes: Sequence[str]) -> CandidateScore:
        candidate = self.genome.repair(vector)
        key = vector_key(candidate)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        result = self.score(candidate, notes)
        self.cache[key] = result
        self.evaluations += 1
        return result
