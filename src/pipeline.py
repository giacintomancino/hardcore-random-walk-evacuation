"""Command-line entry point for hard-core walker diffusion and evacuation experiments."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from scipy import stats

from src.evacuation import (
    CorridorRoom,
    EvacuationSimulator,
    Room,
    run_bias_sweep,
    run_door_width_sweep,
    sample_upper_corridor_positions,
)
from src.plots import (
    plot_corridor_panels,
    plot_diffusion_vs_density,
    plot_evacuation_curves,
    plot_evacuation_snapshots,
    plot_lattice_snapshots,
    plot_msd_curves,
    plot_sweep_curve,
    plot_unwrapped_trajectories,
)
from src.walker_simulation import run_ensemble, simulate_walkers

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(config_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_config(config_path)

    out_dir = (repo_root / cfg["paths"]["output_dir"]).resolve()
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hard-core diffusion & MSD characterization
    diff_cfg = cfg["diffusion"]
    L = int(diff_cfg["lattice_size"])
    n_steps = int(diff_cfg["n_steps"])
    record_every = int(diff_cfg["record_every"])
    n_runs = int(diff_cfg["n_runs"])
    densities = [float(r) for r in diff_cfg["densities"]]
    seed = int(diff_cfg["seed"])
    d_free = float(diff_cfg["d_free"])
    fit_start_frac = float(diff_cfg.get("fit_start_fraction", 0.30))

    n_frames = n_steps // record_every + 1
    fit_start_idx = max(1, int(n_frames * fit_start_frac))

    msd_data: Dict[float, tuple[np.ndarray, np.ndarray]] = {}
    d_vals: Dict[float, float] = {}
    summary_rows = []

    for rho in densities:
        n_walkers = max(1, int(round(rho * L * L)))
        msd_mc = run_ensemble(L=L, rho=rho, n_steps=n_steps, n_runs=n_runs, record_every=record_every, seed=seed)
        tau = np.arange(n_frames, dtype=float) * record_every / n_walkers
        msd_data[rho] = (tau, msd_mc)

        slope, _, r_val, *_ = stats.linregress(tau[fit_start_idx:], msd_mc[fit_start_idx:])
        d_eff = float(slope / 4.0)
        d_vals[rho] = d_eff
        summary_rows.append(
            {
                "rho": rho,
                "n_walkers": n_walkers,
                "D_eff": d_eff,
                "D_eff_over_D0": d_eff / d_free if d_free > 0 else np.nan,
                "mean_field_1_minus_rho": 1.0 - rho,
                "fit_r2": float(r_val ** 2),
            }
        )

    with (tbl_dir / "diffusion_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["rho", "n_walkers", "D_eff", "D_eff_over_D0", "mean_field_1_minus_rho", "fit_r2"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    plot_msd_curves(msd_data=msd_data, d_vals=d_vals, d_free=d_free, output_path=fig_dir / "fig1_msd.png")
    plot_diffusion_vs_density(
        densities=densities, d_vals=d_vals, d_free=d_free, output_path=fig_dir / "fig2_diffusion_vs_density.png"
    )

    sample_frames = [0, 10, 50, 200]
    max_snap_frame = min(max(sample_frames), n_frames - 1)
    valid_sample_frames = [fr for fr in sample_frames if fr <= max_snap_frame]
    rng_snap = np.random.default_rng(seed + 99)
    snapshots_by_rho = {}
    for rho in densities:
        n_walkers = max(1, int(round(rho * L * L)))
        pos_s = simulate_walkers(
            L=L, N=n_walkers, n_steps=max_snap_frame * record_every, rng=rng_snap, record_every=record_every
        )
        snapshots_by_rho[rho] = (n_walkers, pos_s, valid_sample_frames)
    plot_lattice_snapshots(
        snapshots_by_rho=snapshots_by_rho, L=L, record_every=record_every, output_path=fig_dir / "fig3_snapshots.png"
    )

    rho_tr = densities[0]
    n_tr = max(1, int(round(rho_tr * L * L)))
    tr_steps = int(diff_cfg.get("trajectory_n_steps", 80000))
    tr_rec = int(diff_cfg.get("trajectory_record_every", 20))
    pos_tr = simulate_walkers(L=L, N=n_tr, n_steps=tr_steps, rng=np.random.default_rng(seed + 5), record_every=tr_rec)
    plot_unwrapped_trajectories(
        pos_tr=pos_tr,
        L=L,
        rho=rho_tr,
        n_steps=tr_steps,
        max_walkers=int(diff_cfg.get("trajectory_max_walkers", 12)),
        output_path=fig_dir / "fig4_trajectories.png",
    )

    # 2. Evacuation experiments
    ev_cfg = cfg["evacuation"]
    room_cfg = ev_cfg["room"]

    snap_cfg = ev_cfg["snapshots"]
    room_snap = Room(
        Lx=int(room_cfg["lx"]),
        Ly=int(room_cfg["ly"]),
        door_y=int(room_cfg["door_y"]),
        door_positions=list(room_cfg["door_positions"]),
    )
    sim_snap = EvacuationSimulator(
        room=room_snap, n_agents=int(snap_cfg["n_agents"]), bias=float(snap_cfg["bias"]), seed=int(snap_cfg["seed"])
    )
    sim_snap.run(max_steps=int(snap_cfg["max_steps"]), record_every=int(snap_cfg["record_every"]))
    plot_evacuation_snapshots(sim_snap, record_every=int(snap_cfg["record_every"]), output_path=fig_dir / "fig5_evacuation_snapshots.png")

    dw_cfg = ev_cfg["door_width"]
    widths = [int(w) for w in dw_cfg["widths"]]
    dw_res = run_door_width_sweep(
        lx=int(room_cfg["lx"]),
        ly=int(room_cfg["ly"]),
        door_y=int(room_cfg["door_y"]),
        widths=widths,
        n_agents=int(dw_cfg["n_agents"]),
        bias=float(dw_cfg["bias"]),
        max_steps=int(dw_cfg["max_steps"]),
        record_every=int(dw_cfg["record_every"]),
        n_runs=int(dw_cfg["n_runs"]),
        base_seed=int(ev_cfg["seed"]),
    )
    plot_sweep_curve(
        x_values=widths,
        results=dw_res,
        xlabel="Door width (cells)",
        title=f"Evacuation Time vs Door Width (N={dw_cfg['n_agents']}, bias={dw_cfg['bias']})",
        color="#3F51B5",
        marker="o",
        output_path=fig_dir / "fig6_evacuation_vs_door.png",
    )

    bias_cfg = ev_cfg["bias_sweep"]
    biases = [float(b) for b in bias_cfg["biases"]]
    bias_res = run_bias_sweep(
        lx=int(room_cfg["lx"]),
        ly=int(room_cfg["ly"]),
        door_y=int(room_cfg["door_y"]),
        door_positions=list(room_cfg["door_positions"]),
        biases=biases,
        n_agents=int(bias_cfg["n_agents"]),
        max_steps=int(bias_cfg["max_steps"]),
        record_every=int(bias_cfg["record_every"]),
        n_runs=int(bias_cfg["n_runs"]),
        base_seed=int(ev_cfg["seed"]),
    )
    plot_sweep_curve(
        x_values=biases,
        results=bias_res,
        xlabel="Directional bias beta (0 = random, 1 = toward exit)",
        title="Evacuation Time vs Directional Bias",
        color="#E53935",
        marker="s",
        output_path=fig_dir / "fig7_evacuation_vs_bias.png",
    )

    corr_cfg = ev_cfg["corridor"]
    corr_widths = [int(w) for w in corr_cfg["widths"]]
    sims_by_width: Dict[int, EvacuationSimulator] = {}
    for bw in corr_widths:
        c_room = CorridorRoom(Lx=int(corr_cfg["lx"]), Ly=int(corr_cfg["ly"]), bottleneck_width=bw)
        rng_c = np.random.default_rng(int(ev_cfg["seed"]))
        init_pos = sample_upper_corridor_positions(c_room, n_agents=int(corr_cfg["n_agents"]), rng=rng_c)
        c_sim = EvacuationSimulator(
            room=c_room, n_agents=int(corr_cfg["n_agents"]), bias=float(corr_cfg["bias"]), seed=int(ev_cfg["seed"]), initial_positions=init_pos
        )
        c_sim.run(max_steps=int(corr_cfg["max_steps"]) // 4, record_every=int(corr_cfg["record_every"]))
        sims_by_width[bw] = c_sim
    plot_corridor_panels(sims_by_width=sims_by_width, output_path=fig_dir / "fig8_corridor_bottleneck.png")

    flux_cfg = ev_cfg["flux"]
    flux_rec = int(flux_cfg["record_every"])
    curves = []
    for item in flux_cfg["configs"]:
        f_room = Room(
            Lx=int(room_cfg["lx"]),
            Ly=int(room_cfg["ly"]),
            door_y=int(room_cfg["door_y"]),
            door_positions=list(item["door_positions"]),
        )
        f_sim = EvacuationSimulator(room=f_room, n_agents=int(item["n_agents"]), bias=float(item["bias"]), seed=int(flux_cfg["seed"]))
        f_sim.run(max_steps=int(flux_cfg["max_steps"]), record_every=flux_rec)
        t_axis = np.arange(len(f_sim.n_remaining), dtype=float) * flux_rec
        frac = np.asarray(f_sim.n_remaining, dtype=float) / max(1, f_sim.N_init)
        curves.append((t_axis, frac, str(item["label"])))
    plot_evacuation_curves(curves=curves, output_path=fig_dir / "fig9_evacuation_curves.png")

    logger.info("Pipeline completed. Outputs written to %s", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hard-core random walker and evacuation simulations.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    run_pipeline(config_path=args.config)


if __name__ == "__main__":
    main()
