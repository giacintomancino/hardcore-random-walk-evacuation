"""Geometry definitions and hard-core evacuation simulation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set

import numpy as np


@dataclass
class Room:
    """Rectangular room with walls along boundaries except open exit cells at ``door_y``."""

    Lx: int = 30
    Ly: int = 20
    door_y: int = 0
    door_positions: List[int] = field(default_factory=lambda: [14, 15])

    def __post_init__(self) -> None:
        if self.Lx <= 0 or self.Ly <= 0:
            raise ValueError("Room dimensions `Lx` and `Ly` must be positive.")
        if not (0 <= self.door_y < self.Ly):
            raise ValueError("`door_y` must lie within [0, Ly - 1].")
        self._door_set: Set[int] = {x for x in self.door_positions if 0 <= x < self.Lx}

    def is_wall(self, x: int, y: int) -> bool:
        if x < 0 or x >= self.Lx or y < 0 or y >= self.Ly:
            return True
        if y == self.door_y and x not in self._door_set:
            return True
        return False

    def is_exit(self, x: int, y: int) -> bool:
        return y < self.door_y and x in self._door_set


@dataclass
class CorridorRoom(Room):
    """Corridor geometry with a horizontal bottleneck constriction at ``y = Ly // 2``."""

    bottleneck_width: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.bottleneck_width < 0 or self.bottleneck_width > self.Lx:
            raise ValueError("`bottleneck_width` must lie in [0, Lx].")
        start_x = (self.Lx - self.bottleneck_width) // 2
        self.bottleneck_y = self.Ly // 2
        self.bottleneck_xs: Set[int] = set(range(start_x, start_x + self.bottleneck_width))

    def is_wall(self, x: int, y: int) -> bool:
        if super().is_wall(x, y):
            return True
        if y == self.bottleneck_y and x not in self.bottleneck_xs:
            return True
        return False


class EvacuationSimulator:
    """Monte Carlo evacuation model with hard-core exclusion and directional exit bias."""

    DX = np.array([0, 0, 1, -1], dtype=np.int32)
    DY = np.array([1, -1, 0, 0], dtype=np.int32)

    def __init__(
        self,
        room: Room,
        n_agents: int,
        bias: float = 0.4,
        seed: Optional[int] = 0,
        initial_positions: Optional[np.ndarray] = None,
    ) -> None:
        if not (0.0 <= bias <= 1.0):
            raise ValueError("`bias` must lie in [0.0, 1.0].")
        self.room = room
        self.bias = float(bias)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.evacuated_times: List[int] = []

        if initial_positions is not None:
            self._init_from_positions(initial_positions)
        else:
            self._init_agents_upper_half(n_agents)

        self.N_init = int(len(self.xs))
        self.snapshots: List[np.ndarray] = [self._current_positions()]
        self.n_remaining: List[int] = [self.N_init]

    def _current_positions(self) -> np.ndarray:
        if len(self.xs) == 0:
            return np.empty((0, 2), dtype=np.int32)
        return np.column_stack([self.xs.copy(), self.ys.copy()])

    def _init_agents_upper_half(self, n_agents: int) -> None:
        valid_cells = [
            (x, y)
            for x in range(self.room.Lx)
            for y in range(self.room.Ly // 2, self.room.Ly)
            if not self.room.is_wall(x, y)
        ]
        count = min(max(0, int(n_agents)), len(valid_cells))
        if count == 0:
            self.xs = np.empty(0, dtype=np.int32)
            self.ys = np.empty(0, dtype=np.int32)
            self.occupied = np.zeros((self.room.Lx, self.room.Ly), dtype=bool)
            return

        chosen = self.rng.choice(len(valid_cells), size=count, replace=False)
        self.xs = np.array([valid_cells[int(c)][0] for c in chosen], dtype=np.int32)
        self.ys = np.array([valid_cells[int(c)][1] for c in chosen], dtype=np.int32)
        self._rebuild_occupancy()

    def _init_from_positions(self, positions: np.ndarray) -> None:
        arr = np.asarray(positions, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("`initial_positions` must have shape (N, 2).")
        seen = set()
        valid_xs: List[int] = []
        valid_ys: List[int] = []
        for x, y in arr:
            xi, yi = int(x), int(y)
            if 0 <= xi < self.room.Lx and 0 <= yi < self.room.Ly and not self.room.is_wall(xi, yi):
                if (xi, yi) not in seen:
                    seen.add((xi, yi))
                    valid_xs.append(xi)
                    valid_ys.append(yi)
        self.xs = np.array(valid_xs, dtype=np.int32)
        self.ys = np.array(valid_ys, dtype=np.int32)
        self._rebuild_occupancy()

    def _rebuild_occupancy(self) -> None:
        self.occupied = np.zeros((self.room.Lx, self.room.Ly), dtype=bool)
        if len(self.xs) > 0:
            self.occupied[self.xs, self.ys] = True

    def _direction_probs(self, xi: int, yi: int) -> np.ndarray:
        weights = np.array([1.0, 1.0 + 3.0 * self.bias, 1.0, 1.0], dtype=np.float64)
        for d in range(4):
            nx = xi + int(self.DX[d])
            ny = yi + int(self.DY[d])
            if 0 <= nx < self.room.Lx and 0 <= ny < self.room.Ly:
                if self.room.is_wall(nx, ny):
                    weights[d] = 0.0
            elif self.room.is_exit(nx, ny):
                pass
            else:
                weights[d] = 0.0

        total = float(weights.sum())
        if total <= 0.0:
            return np.full(4, 0.25, dtype=np.float64)
        return weights / total

    def step(self) -> None:
        if len(self.xs) == 0:
            return
        self.step_count += 1

        idx = int(self.rng.integers(len(self.xs)))
        xi, yi = int(self.xs[idx]), int(self.ys[idx])

        probs = self._direction_probs(xi, yi)
        d = int(self.rng.choice(4, p=probs))
        nx = xi + int(self.DX[d])
        ny = yi + int(self.DY[d])

        if self.room.is_exit(nx, ny):
            self.occupied[xi, yi] = False
            self.xs = np.delete(self.xs, idx)
            self.ys = np.delete(self.ys, idx)
            self.evacuated_times.append(self.step_count)
            return

        if 0 <= nx < self.room.Lx and 0 <= ny < self.room.Ly:
            if not self.occupied[nx, ny] and not self.room.is_wall(nx, ny):
                self.occupied[xi, yi] = False
                self.xs[idx] = nx
                self.ys[idx] = ny
                self.occupied[nx, ny] = True

    def run(self, max_steps: int, record_every: int = 200) -> bool:
        """Run up to ``max_steps`` or until evacuation completes. Returns True if cleared."""
        if max_steps < 0:
            raise ValueError("`max_steps` must be non-negative.")
        if record_every <= 0:
            raise ValueError("`record_every` must be positive.")

        for s in range(max_steps):
            self.step()
            if s % record_every == 0:
                self.snapshots.append(self._current_positions())
                self.n_remaining.append(int(len(self.xs)))
            if len(self.xs) == 0:
                return True
        return len(self.xs) == 0

    def render_grid(self, snap_idx: int = -1) -> np.ndarray:
        """Render room state grid: 0=empty, 1=agent, 2=wall, 3=exit door."""
        grid = np.zeros((self.room.Lx, self.room.Ly), dtype=np.int8)
        for x in range(self.room.Lx):
            for y in range(self.room.Ly):
                if self.room.is_wall(x, y):
                    grid[x, y] = 2
        for xd in self.room.door_positions:
            if 0 <= xd < self.room.Lx:
                grid[xd, self.room.door_y] = 3
        if self.snapshots:
            snp = self.snapshots[snap_idx]
            for xi, yi in snp:
                if 0 <= xi < self.room.Lx and 0 <= yi < self.room.Ly:
                    grid[xi, yi] = 1
        return grid


def sample_upper_corridor_positions(
    room: CorridorRoom, n_agents: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample initial agent coordinates strictly in the upper half above a corridor bottleneck."""
    valid = [
        (x, y)
        for x in range(room.Lx)
        for y in range(room.bottleneck_y + 1, room.Ly)
        if not room.is_wall(x, y)
    ]
    count = min(max(0, int(n_agents)), len(valid))
    if count == 0:
        return np.empty((0, 2), dtype=np.int32)
    chosen = rng.choice(len(valid), size=count, replace=False)
    return np.array([valid[int(c)] for c in chosen], dtype=np.int32)


def run_door_width_sweep(
    lx: int,
    ly: int,
    door_y: int,
    widths: Sequence[int],
    n_agents: int,
    bias: float,
    max_steps: int,
    record_every: int,
    n_runs: int,
    base_seed: int,
) -> dict[int, List[int]]:
    """Measure evacuation steps across door widths over multiple seeds."""
    results: dict[int, List[int]] = {}
    center = lx // 2
    for dw in widths:
        door_xs = list(range(center - dw // 2, center - dw // 2 + dw))
        times: List[int] = []
        for run_idx in range(n_runs):
            room = Room(Lx=lx, Ly=ly, door_y=door_y, door_positions=door_xs)
            sim = EvacuationSimulator(room, n_agents=n_agents, bias=bias, seed=base_seed + run_idx * 17 + dw)
            cleared = sim.run(max_steps=max_steps, record_every=record_every)
            times.append(sim.step_count if cleared else max_steps)
        results[dw] = times
    return results


def run_bias_sweep(
    lx: int,
    ly: int,
    door_y: int,
    door_positions: Sequence[int],
    biases: Sequence[float],
    n_agents: int,
    max_steps: int,
    record_every: int,
    n_runs: int,
    base_seed: int,
) -> dict[float, List[int]]:
    """Measure evacuation steps across directional bias values over multiple seeds."""
    results: dict[float, List[int]] = {}
    for beta in biases:
        times: List[int] = []
        for run_idx in range(n_runs):
            room = Room(Lx=lx, Ly=ly, door_y=door_y, door_positions=list(door_positions))
            sim = EvacuationSimulator(room, n_agents=n_agents, bias=beta, seed=base_seed + run_idx * 23 + int(beta * 10))
            cleared = sim.run(max_steps=max_steps, record_every=record_every)
            times.append(sim.step_count if cleared else max_steps)
        results[float(beta)] = times
    return results
