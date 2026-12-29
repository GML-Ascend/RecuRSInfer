"""Expert placement representation and invariant checks.

Rows are ordered by layer and global physical slot.  Consecutive slots belong
to one EP rank.  A row contains logical IDs, so the same object can be used to
build vLLM-Ascend's ``physical_to_logical_map`` tensor and its inverse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Placement:
    num_layers: int
    num_logical_experts: int
    ep_size: int
    rows: tuple[tuple[int, ...], ...]
    version: int = 1

    @property
    def num_physical_experts(self) -> int:
        return len(self.rows[0]) if self.rows else self.num_logical_experts

    @property
    def slots_per_rank(self) -> int:
        if self.num_physical_experts % self.ep_size:
            raise ValueError("physical expert count must be divisible by ep_size")
        return self.num_physical_experts // self.ep_size

    @classmethod
    def round_robin(cls, num_layers: int, num_logical_experts: int, ep_size: int) -> "Placement":
        if num_logical_experts % ep_size:
            raise ValueError("num_logical_experts must be divisible by ep_size")
        per_rank = num_logical_experts // ep_size
        row = tuple(e for rank in range(ep_size) for e in range(rank * per_rank, (rank + 1) * per_rank))
        return cls(num_layers, num_logical_experts, ep_size, tuple(row for _ in range(num_layers)))

    @classmethod
    def from_rows(
        cls, rows: Iterable[Iterable[int]], num_logical_experts: int, ep_size: int
    ) -> "Placement":
        normalized = tuple(tuple(int(x) for x in row) for row in rows)
        value = cls(len(normalized), num_logical_experts, ep_size, normalized)
        value.validate()
        return value

    def validate(self) -> None:
        if self.num_layers < 1 or len(self.rows) != self.num_layers:
            raise ValueError("placement layer count is inconsistent")
        if self.num_logical_experts < 1 or self.ep_size < 1:
            raise ValueError("expert and EP counts must be positive")
        if not self.rows or not self.rows[0] or len(self.rows[0]) % self.ep_size:
            raise ValueError("physical rows must be non-empty and divisible by ep_size")
        expected = set(range(self.num_logical_experts))
        for layer, row in enumerate(self.rows):
            if len(row) != len(self.rows[0]):
                raise ValueError(f"layer {layer} has a different physical slot count")
            if any(e not in expected for e in row):
                raise ValueError(f"layer {layer} contains an invalid logical expert")
            # Every logical expert is represented at least once.  A placement
            # with replicas may contain more slots than logical experts.
            if not expected.issubset(row):
                raise ValueError(f"layer {layer} does not cover every logical expert")
            for rank in range(self.ep_size):
                slots = row[rank * self.slots_per_rank : (rank + 1) * self.slots_per_rank]
                if len(slots) != len(set(slots)):
                    raise ValueError(f"layer {layer}, rank {rank} contains duplicate experts")

    def rank_of_slot(self, layer: int, physical: int) -> int:
        if not 0 <= layer < self.num_layers or not 0 <= physical < self.num_physical_experts:
            raise IndexError("placement index out of range")
        return physical // self.slots_per_rank

    def ranks_for_logical(self, layer: int, logical: int) -> tuple[int, ...]:
        if not 0 <= logical < self.num_logical_experts:
            raise IndexError("logical expert out of range")
        return tuple(
            rank for rank in range(self.ep_size)
            if logical in self.rows[layer][rank * self.slots_per_rank : (rank + 1) * self.slots_per_rank]
        )

    def logical_to_physical(self, layer: int) -> tuple[tuple[int, ...], ...]:
        result = [[] for _ in range(self.num_logical_experts)]
        for physical, logical in enumerate(self.rows[layer]):
            result[logical].append(physical)
        return tuple(tuple(v) for v in result)

    def swap(self, layer: int, first: int, second: int) -> "Placement":
        """Swap experts in different ranks, preserving every rank's capacity."""
        if first == second:
            return self
        if not 0 <= layer < self.num_layers:
            raise IndexError("layer out of range")
        if not 0 <= first < self.num_logical_experts or not 0 <= second < self.num_logical_experts:
            raise IndexError("expert out of range")
        row = list(self.rows[layer])
        p_first = next(i for i, expert in enumerate(row) if expert == first)
        p_second = next(i for i, expert in enumerate(row) if expert == second)
        if self.rank_of_slot(layer, p_first) == self.rank_of_slot(layer, p_second):
            return self
        row[p_first], row[p_second] = row[p_second], row[p_first]
        candidate = Placement(self.num_layers, self.num_logical_experts, self.ep_size,
                              self.rows[:layer] + (tuple(row),) + self.rows[layer + 1:], self.version + 1)
        candidate.validate()
        return candidate

    def to_snapshot(self) -> dict:
        self.validate()
        return {
            "version": self.version,
            "ep_size": self.ep_size,
            "target": {
                "num_logical_experts": self.num_logical_experts,
                "num_redundant_experts": self.num_physical_experts - self.num_logical_experts,
                "physical_to_logical_map": [list(row) for row in self.rows],
            },
        }

    def write_snapshot(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(self.to_snapshot(), indent=2) + "\n", encoding="utf-8")
        temp.replace(path)

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "Placement":
        target = snapshot["target"]
        placement = cls.from_rows(
            target["physical_to_logical_map"], target["num_logical_experts"], snapshot["ep_size"]
        )
        if target.get("num_redundant_experts", 0) != placement.num_physical_experts - placement.num_logical_experts:
            raise ValueError("snapshot redundant expert count is inconsistent")
        return placement
