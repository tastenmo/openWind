"""Persist the inputs and results of a standalone optimization case."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .cma_optimizer import BIPOPGeometryOptimizer, CMAAlgorithmConfig
from .geometry import MouthpieceGeometry, TaperedBoreGeometry, ConicalTonehole
from .keys import SUPPORTED_KEYS
from .optimizer import ToneholeLayout
from .tuning import TuningProfile

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class OptimizationCase:
    key_name: str
    tuning: TuningProfile
    mouthpiece: MouthpieceGeometry
    config: CMAAlgorithmConfig
    bore: TaperedBoreGeometry
    holes: ToneholeLayout
    notes: tuple[str, ...] | None = None
    temperature: float = 20.0

    def validate(self) -> None:
        if self.key_name not in SUPPORTED_KEYS:
            raise ValueError(f"Unknown key: {self.key_name}")
        optimizer = BIPOPGeometryOptimizer(
            SUPPORTED_KEYS[self.key_name], self.tuning, self.mouthpiece,
            self.config, self.temperature,
        )
        optimizer._selected_notes(self.notes)
        optimizer.genome.from_geometry(self.bore, self.holes)


def create_case(
    directory: Path | str,
    *,
    key_name: str,
    tuning: TuningProfile,
    mouthpiece: MouthpieceGeometry,
    config: CMAAlgorithmConfig,
    bore: TaperedBoreGeometry,
    holes: ToneholeLayout,
    notes: Sequence[str] | None = None,
    temperature: float = 20.0,
) -> Path:
    """Create a case without replacing an existing directory."""
    case = OptimizationCase(
        key_name, tuning, mouthpiece, config, bore, holes,
        None if notes is None else tuple(notes), temperature,
    )
    case.validate()
    config_data = asdict(config)
    if config_data["logbook_directory"] is not None:
        config_data["logbook_directory"] = str(config_data["logbook_directory"])
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "key_name": key_name,
        "tuning": asdict(tuning),
        "mouthpiece": mouthpiece.to_dict(),
        "temperature": temperature,
        "notes": notes,
        "optimizer": config_data,
    }
    seed = {
        "schema_version": SCHEMA_VERSION,
        "bore": {"name": bore.name, "segments": bore.segments},
        "holes": [asdict(hole) for hole in holes.holes],
    }
    metadata_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    seed_text = json.dumps(seed, indent=2, allow_nan=False) + "\n"
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    (path / "case.json").write_text(metadata_text, encoding="utf-8")
    (path / "seed.json").write_text(seed_text, encoding="utf-8")
    return path


def load_case(directory: Path | str) -> OptimizationCase:
    """Load and validate immutable inputs for a case."""
    path = Path(directory)
    metadata = json.loads((path / "case.json").read_text(encoding="utf-8"))
    seed = json.loads((path / "seed.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION or seed.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported case schema version.")
    mouthpiece_data = metadata["mouthpiece"]
    bore_data = seed["bore"]
    case = OptimizationCase(
        key_name=metadata["key_name"],
        tuning=TuningProfile(**metadata["tuning"]),
        mouthpiece=MouthpieceGeometry(
            mouthpiece_data["name"],
            [tuple(point) for point in mouthpiece_data["segments"]],
            mouthpiece_data["l_mouth_m"],
        ),
        config=CMAAlgorithmConfig(**metadata["optimizer"]),
        bore=TaperedBoreGeometry(
            bore_data["name"], [tuple(point) for point in bore_data["segments"]]
        ),
        holes=ToneholeLayout([ConicalTonehole(**hole) for hole in seed["holes"]]),
        notes=None if metadata["notes"] is None else tuple(metadata["notes"]),
        temperature=metadata["temperature"],
    )
    case.validate()
    return case