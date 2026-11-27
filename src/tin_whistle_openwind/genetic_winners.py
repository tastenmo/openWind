"""Persistence for compatible genetic-optimization winners."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from .pareto import pareto_order, pareto_select

_ARCHIVE_VERSION = 1
_MAX_WINNERS = 10
_MAX_PARETO_WINNERS = 100


@contextmanager
def _archive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class WinnerArchive:
    """Keep the best ten distinct genomes for one exact scoring context."""

    def __init__(self, directory: Path, context: dict) -> None:
        canonical = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.context = json.loads(canonical)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.path = directory / f"{digest}.json"
        self.lock_path = directory / f"{digest}.lock"
        self.pareto = self.context.get("selection_mode") == "pareto"

    def _read_full(
        self,
    ) -> list[tuple[tuple[float, ...], tuple[float, float], tuple[float, ...] | None]]:
        try:
            with self.path.open(encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return []
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid genetic winner archive: {self.path}") from error
        if (
            not isinstance(data, dict)
            or data.get("version") != _ARCHIVE_VERSION
            or data.get("context") != self.context
            or not isinstance(data.get("winners"), list)
            or len(data["winners"]) > (_MAX_PARETO_WINNERS if self.pareto else _MAX_WINNERS)
        ):
            raise ValueError(f"Invalid genetic winner archive: {self.path}")
        winners = []
        for item in data["winners"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid genetic winner archive: {self.path}")
            genome = item.get("genome")
            rank = item.get("rank")
            objectives = item.get("objectives")
            if (
                not isinstance(genome, list)
                or len(genome) not in (
                    (31, 32) if self.context.get("genome_schema") in (2, 4, 6) else (20, 21)
                )
                or not isinstance(rank, list)
                or len(rank) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in genome + rank
                )
                or rank[0] < 0
                or (rank[1] < 0 and self.context.get("scoring_revision", 0) < 4)
                or (
                    self.pareto and (
                        not isinstance(objectives, list)
                        or len(objectives) != len(self.context.get("objective_names", []))
                        or not objectives
                        or any(
                            isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) for value in objectives
                        )
                    )
                )
            ):
                raise ValueError(f"Invalid genetic winner archive: {self.path}")
            winners.append((
                tuple(float(v) for v in genome), (float(rank[0]), float(rank[1])),
                tuple(float(v) for v in objectives) if self.pareto else None,
            ))
        if len({genome for genome, _, _ in winners}) != len(winners):
            raise ValueError(f"Invalid genetic winner archive: {self.path}")
        return winners

    def _read(self) -> list[tuple[tuple[float, ...], tuple[float, float]]]:
        return [(genome, rank) for genome, rank, _ in self._read_full()]

    def load(self) -> list[tuple[float, ...]]:
        with _archive_lock(self.lock_path):
            return [genome for genome, _ in self._read()]

    def merge(
        self, winners: list[tuple[tuple[float, ...], tuple[float, float]]]
    ) -> None:
        if self.pareto:
            raise ValueError("Pareto archives require objective vectors.")
        with _archive_lock(self.lock_path):
            combined = dict(self._read())
            current: dict[tuple[float, ...], tuple[float, float]] = {}
            for genome, rank in winners:
                if genome not in current or rank < current[genome]:
                    current[genome] = rank
            combined.update(current)
            best = sorted(combined.items(), key=lambda item: (item[1], item[0]))[:_MAX_WINNERS]
            self._write({
                "version": _ARCHIVE_VERSION,
                "context": self.context,
                "winners": [{"genome": genome, "rank": rank} for genome, rank in best],
            })

    def merge_pareto(
        self,
        winners: list[tuple[tuple[float, ...], tuple[float, float], tuple[float, ...]]],
    ) -> None:
        if not self.pareto:
            raise ValueError("Cannot store Pareto objectives in a scalar archive.")
        expected = len(self.context.get("objective_names", []))
        for genome, rank, objectives in winners:
            if (
                not expected or len(objectives) != expected
                or len(genome) not in (
                    (31, 32) if self.context.get("genome_schema") in (2, 4, 6) else (20, 21)
                )
                or len(rank) != 2
                or not all(math.isfinite(value) for value in (*genome, *rank, *objectives))
                or rank[0] < 0
            ):
                raise ValueError("Invalid Pareto archive entry.")
        with _archive_lock(self.lock_path):
            combined = {
                genome: (rank, objectives)
                for genome, rank, objectives in self._read_full()
            }
            combined.update({genome: (rank, objectives) for genome, rank, objectives in winners})
            items = list(combined.items())
            if not items:
                return
            values = np.asarray([item[1][1] for item in items], dtype=float)
            chosen = pareto_select(values, _MAX_PARETO_WINNERS, front_only=True)
            ranks, _ = pareto_order(values)
            scalar_best = min(
                (index for index in range(len(items)) if ranks[index] == 0),
                key=lambda index: items[index][1][0],
            )
            if scalar_best not in chosen:
                chosen[-1] = scalar_best
            best = sorted((items[index] for index in chosen), key=lambda item: (item[1][0], item[0]))
            self._write({
                "version": _ARCHIVE_VERSION,
                "context": self.context,
                "winners": [
                    {"genome": genome, "rank": rank, "objectives": objectives}
                    for genome, (rank, objectives) in best
                ],
            })

    def _write(self, payload: dict) -> None:
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=self.path.name + ".", suffix=".tmp", delete=False,
            ) as file:
                temporary = file.name
                json.dump(payload, file, indent=2, allow_nan=False)
                file.write("\n")
            os.replace(temporary, self.path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
