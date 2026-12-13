"""Unit tests for hard-core exclusion, periodic unwrapping, and room/corridor evacuation."""

from __future__ import annotations

import numpy as np

from src.evacuation import CorridorRoom, EvacuationSimulator, Room
from src.walker_simulation import compute_msd, lattice_snapshot, simulate_walkers


def test_hard_core_exclusion_on_pbc_lattice() -> None:
    L, N, n_steps = 12, 60, 2000
    pos = simulate_walkers(L=L, N=N, n_steps=n_steps, rng=np.random.default_rng(123), record_every=100)
    for frame in pos:
        grid = lattice_snapshot(frame, L=L)
        assert int(grid.sum()) == N


def test_msd_non_negative_and_grows_with_time() -> None:
    pos = simulate_walkers(L=20, N=10, n_steps=2000, rng=np.random.default_rng(9), record_every=50)
    msd = compute_msd(pos, L=20)
    assert msd[0] == 0.0
    assert np.all(msd >= 0.0)
    assert msd[-1] > msd[0]


def test_room_evacuation_respects_walls_and_hard_core() -> None:
    room = Room(Lx=16, Ly=12, door_y=0, door_positions=[7, 8])
    sim = EvacuationSimulator(room=room, n_agents=40, bias=0.6, seed=5)
    sim.run(max_steps=5000, record_every=250)

    for snap in sim.snapshots:
        unique_cells = {tuple(row) for row in snap}
        assert len(unique_cells) == len(snap)
        for x, y in snap:
            assert not room.is_wall(int(x), int(y))


def test_corridor_bottleneck_blocks_unauthorized_cells() -> None:
    c_room = CorridorRoom(Lx=8, Ly=20, bottleneck_width=2)
    sim = EvacuationSimulator(room=c_room, n_agents=15, bias=0.5, seed=17)
    sim.run(max_steps=1000, record_every=200)
    for snap in sim.snapshots:
        for x, y in snap:
            assert not c_room.is_wall(int(x), int(y))
