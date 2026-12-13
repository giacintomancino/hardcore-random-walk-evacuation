"""Core Monte Carlo simulation and MSD analysis for hard-core walkers on a 2D PBC lattice."""

from __future__ import annotations

from typing import Optional

import numpy as np

DX = np.array([1, -1, 0, 0], dtype=np.int32)
DY = np.array([0, 0, 1, -1], dtype=np.int32)


def simulate_walkers(
    L: int,
    N: int,
    n_steps: int,
    rng: Optional[np.random.Generator] = None,
    record_every: int = 1,
) -> np.ndarray:
    """Simulate N hard-core walkers on an LxL periodic lattice using random sequential updates."""
    if L <= 0:
        raise ValueError("Lattice size `L` must be positive.")
    if N < 0 or N > L * L:
        raise ValueError(f"Number of walkers `N` ({N}) must lie in [0, {L * L}].")
    if n_steps < 0:
        raise ValueError("`n_steps` must be non-negative.")
    if record_every <= 0:
        raise ValueError("`record_every` must be positive.")

    gen = rng if rng is not None else np.random.default_rng()

    occupied = np.zeros((L, L), dtype=bool)
    xs = np.empty(N, dtype=np.int32)
    ys = np.empty(N, dtype=np.int32)

    if N > 0:
        flat_sites = gen.choice(L * L, size=N, replace=False)
        xs = (flat_sites % L).astype(np.int32)
        ys = (flat_sites // L).astype(np.int32)
        occupied[xs, ys] = True

    n_frames = n_steps // record_every + 1
    positions_out = np.empty((n_frames, N, 2), dtype=np.int32)
    positions_out[0, :, 0] = xs
    positions_out[0, :, 1] = ys

    frame = 1
    for step in range(1, n_steps + 1):
        if N > 0:
            idx = int(gen.integers(N))
            d = int(gen.integers(4))
            nx = (int(xs[idx]) + int(DX[d])) % L
            ny = (int(ys[idx]) + int(DY[d])) % L

            if not occupied[nx, ny]:
                occupied[xs[idx], ys[idx]] = False
                xs[idx] = nx
                ys[idx] = ny
                occupied[nx, ny] = True

        if step % record_every == 0:
            positions_out[frame, :, 0] = xs
            positions_out[frame, :, 1] = ys
            frame += 1

    return positions_out


def compute_msd(positions: np.ndarray, L: int) -> np.ndarray:
    """Compute ensemble-averaged Mean Squared Displacement with periodic boundary unwrapping."""
    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("`positions` must have shape (n_frames, N, 2).")
    if L <= 0:
        raise ValueError("Lattice size `L` must be positive.")

    n_frames, n_walkers, _ = positions.shape
    if n_walkers == 0:
        return np.zeros(n_frames, dtype=np.float64)

    coords = positions.astype(np.float64)
    steps = np.diff(coords, axis=0)
    steps -= L * np.round(steps / L)

    cum_disp = np.zeros((n_frames, n_walkers, 2), dtype=np.float64)
    np.cumsum(steps, axis=0, out=cum_disp[1:])

    return np.mean(cum_disp[:, :, 0] ** 2 + cum_disp[:, :, 1] ** 2, axis=1)


def run_ensemble(
    L: int,
    rho: float,
    n_steps: int,
    n_runs: int,
    record_every: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Run independent Monte Carlo realizations and return average MSD across runs."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError("Density `rho` must lie in [0.0, 1.0].")
    if n_runs <= 0:
        raise ValueError("`n_runs` must be positive.")

    n_walkers = int(round(rho * L * L))
    n_frames = n_steps // record_every + 1
    rng = np.random.default_rng(seed)

    msd_sum = np.zeros(n_frames, dtype=np.float64)
    for _ in range(n_runs):
        pos = simulate_walkers(L, n_walkers, n_steps, rng=rng, record_every=record_every)
        msd_sum += compute_msd(pos, L)

    return msd_sum / n_runs


def lattice_snapshot(positions_frame: np.ndarray, L: int) -> np.ndarray:
    """Build a boolean occupancy grid (L, L) from walker coordinates at a single frame."""
    grid = np.zeros((L, L), dtype=bool)
    if len(positions_frame) > 0:
        grid[positions_frame[:, 0], positions_frame[:, 1]] = True
    return grid
