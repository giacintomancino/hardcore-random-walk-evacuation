"""Plotting helpers for hard-core diffusion and evacuation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.evacuation import EvacuationSimulator

DIFFUSION_COLORS = {0.1: "#2196F3", 0.3: "#FF9800", 0.5: "#E53935", "free": "#4CAF50"}
DIFFUSION_MARKERS = {0.1: "o", 0.3: "s", 0.5: "^"}
CMAP_ROOM = ListedColormap(["#ECEFF1", "#1565C0", "#B71C1C", "#4CAF50"])


def apply_base_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "figure.dpi": 150,
        }
    )


def plot_msd_curves(
    msd_data: Dict[float, tuple[np.ndarray, np.ndarray]],
    d_vals: Dict[float, float],
    d_free: float,
    output_path: Path,
) -> None:
    apply_base_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Mean Squared Displacement - Hard-Core Exclusion vs Free Walker", fontsize=13, fontweight="bold")

    tau_max = max(float(tau[-1]) for tau, _ in msd_data.values())
    tau_ref = np.linspace(1.0, tau_max, 500)

    for ax, is_loglog in zip(axes, [False, True]):
        ax.plot(tau_ref, 4.0 * d_free * tau_ref, color=DIFFUSION_COLORS["free"], lw=2.2, ls="--", label=f"Free walker D0={d_free}")
        for rho, (tau, msd) in msd_data.items():
            ax.plot(
                tau[::3],
                msd[::3],
                color=DIFFUSION_COLORS.get(rho, "#1565C0"),
                lw=2.0,
                marker=DIFFUSION_MARKERS.get(rho, "o"),
                ms=3.5,
                markevery=15,
                label=f"rho={rho:.1f} (D_eff={d_vals[rho]:.3f})",
            )
        if is_loglog:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Per-walker time tau = t_MC / N [log]")
            ax.set_ylabel("MSD [log]")
            ax.set_title("Log-log diffusive scaling")
            t2 = np.array([10.0, tau_max])
            ax.plot(t2, t2, color="grey", lw=1.2, ls=":", label="Slope 1 reference")
            ax.legend(loc="lower right", framealpha=0.9)
        else:
            ax.set_xlabel("Per-walker time tau = t_MC / N")
            ax.set_ylabel("MSD (lattice sites^2)")
            ax.set_title("Linear scale long-time diffusion")
            ax.legend(loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_diffusion_vs_density(
    densities: Sequence[float],
    d_vals: Dict[float, float],
    d_free: float,
    output_path: Path,
) -> None:
    apply_base_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rho_arr = np.asarray(list(densities), dtype=float)
    d_arr = np.asarray([d_vals[r] for r in densities], dtype=float)

    ax.axhline(d_free, color=DIFFUSION_COLORS["free"], ls="--", lw=1.8, label=f"D0 = {d_free}")
    ax.plot(rho_arr, d_arr, "o-", color="#3F51B5", lw=2.0, ms=8, zorder=5, label="Simulated D_eff")
    for r, d in zip(rho_arr, d_arr):
        ax.annotate(f"{d:.4f}", (r, d), textcoords="offset points", xytext=(6, 5), fontsize=9)

    rho_th = np.linspace(0.0, 0.95, 300)
    ax.plot(rho_th, d_free * (1.0 - rho_th), color="#9C27B0", ls="-.", lw=1.8, label="Mean-field D0*(1 - rho)")
    ax.set_xlabel("Density rho = N / L^2")
    ax.set_ylabel("Effective diffusion coefficient D_eff")
    ax.set_title("Effective Diffusion vs Density", fontweight="bold")
    ax.set_xlim(0.0, 0.65)
    ax.set_ylim(0.0, d_free * 1.15)
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_lattice_snapshots(
    snapshots_by_rho: Dict[float, tuple[int, np.ndarray, Sequence[int]]],
    L: int,
    record_every: int,
    output_path: Path,
) -> None:
    apply_base_style()
    densities = list(snapshots_by_rho.keys())
    sample_frames = list(next(iter(snapshots_by_rho.values()))[2])
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(len(densities), len(sample_frames) + 1, width_ratios=[1] * len(sample_frames) + [0.07], hspace=0.08, wspace=0.05)
    cmap_p = ListedColormap(["#F0F4F8", "#1565C0"])

    for row, rho in enumerate(densities):
        n_walkers, pos, frames = snapshots_by_rho[rho]
        for col, fi in enumerate(frames):
            ax = fig.add_subplot(gs[row, col])
            grid = np.zeros((L, L), dtype=int)
            if len(pos[fi]) > 0:
                grid[pos[fi, :, 0], pos[fi, :, 1]] = 1
            ax.imshow(grid.T, cmap=cmap_p, vmin=0, vmax=1, origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"tau = {fi * record_every / n_walkers:.0f}" if fi > 0 else "tau = 0", fontsize=10)
            if col == 0:
                ax.set_ylabel(f"rho = {rho:.1f}\nN={n_walkers}", fontsize=10)

    cb_ax = fig.add_subplot(gs[:, -1])
    sm = mpl.cm.ScalarMappable(cmap=cmap_p, norm=mpl.colors.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cb_ax)
    cb.set_ticks([0.25, 0.75])
    cb.set_ticklabels(["empty", "walker"])

    fig.suptitle(f"Lattice Configurations (L={L}, Periodic BC)", fontsize=12, fontweight="bold")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_unwrapped_trajectories(
    pos_tr: np.ndarray,
    L: int,
    rho: float,
    n_steps: int,
    max_walkers: int,
    output_path: Path,
) -> None:
    apply_base_style()
    n_show = min(max_walkers, pos_tr.shape[1])
    fig, ax = plt.subplots(figsize=(7, 7))
    palette = plt.cm.tab10(np.linspace(0, 1, max(1, n_show)))

    for i in range(n_show):
        p = pos_tr[:, i, :].astype(float)
        steps = np.diff(p, axis=0)
        steps -= L * np.round(steps / L)
        ux = np.concatenate([[0.0], np.cumsum(steps[:, 0])])
        uy = np.concatenate([[0.0], np.cumsum(steps[:, 1])])
        ax.plot(ux, uy, color=palette[i], lw=0.8, alpha=0.75)
        ax.scatter(ux[0], uy[0], color=palette[i], s=55, zorder=5, marker="o")
        ax.scatter(ux[-1], uy[-1], color=palette[i], s=55, zorder=5, marker="*")

    ax.set_xlabel("Delta x (unwrapped, lattice units)")
    ax.set_ylabel("Delta y (unwrapped, lattice units)")
    ax.set_title(f"Unwrapped Trajectories of {n_show} Walkers (rho={rho}, {n_steps:,} steps)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_room_snapshot(sim: EvacuationSimulator, snap_idx: int, ax: plt.Axes, title: str = "") -> None:
    grid = sim.render_grid(snap_idx)
    ax.imshow(grid.T, cmap=CMAP_ROOM, vmin=0, vmax=3, origin="lower", interpolation="nearest", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    door_x = float(np.mean(sim.room.door_positions))
    ax.annotate("EXIT", xy=(door_x, -0.5), xycoords="data", ha="center", fontsize=7, color="#1B5E20", fontweight="bold")


def plot_evacuation_snapshots(sim: EvacuationSimulator, record_every: int, output_path: Path) -> None:
    apply_base_style()
    n_snaps = len(sim.snapshots)
    indices = np.linspace(0, max(0, n_snaps - 1), 6, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.suptitle(f"Room Evacuation Snapshots (N={sim.N_init} agents, bias={sim.bias})", fontsize=12, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color="#ECEFF1", label="Empty cell"),
        mpatches.Patch(color="#1565C0", label="Agent"),
        mpatches.Patch(color="#B71C1C", label="Wall"),
        mpatches.Patch(color="#4CAF50", label="Exit door"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=4, fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.01))

    for ax, idx in zip(axes.flat, indices):
        n_evac = sim.N_init - len(sim.snapshots[idx])
        t = int(idx) * record_every
        plot_room_snapshot(sim, int(idx), ax, f"t = {t:,} | evacuated: {n_evac}/{sim.N_init}")

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.96])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sweep_curve(
    x_values: Sequence[float],
    results: Dict[float, List[int]] | Dict[int, List[int]],
    xlabel: str,
    title: str,
    color: str,
    marker: str,
    output_path: Path,
) -> None:
    apply_base_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x_arr = np.asarray(list(x_values), dtype=float)
    means = np.asarray([np.mean(results[k]) for k in x_values], dtype=float)
    stds = np.asarray([np.std(results[k]) for k in x_values], dtype=float)

    ax.errorbar(x_arr, means, yerr=stds, fmt=f"{marker}-", color=color, lw=2.0, ms=8, capsize=5, capthick=1.8, label="Mean +/- std")
    ax.fill_between(x_arr, means - stds, means + stds, alpha=0.15, color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Total evacuation time (MC steps)")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_corridor_panels(sims_by_width: Dict[int, EvacuationSimulator], output_path: Path) -> None:
    apply_base_style()
    widths = list(sims_by_width.keys())
    fig, axes = plt.subplots(1, len(widths), figsize=(3.2 * len(widths), 7))
    if len(widths) == 1:
        axes = [axes]
    fig.suptitle("Corridor Bottleneck Mid-Evacuation Snapshots", fontsize=11, fontweight="bold")
    for ax, bw in zip(axes, widths):
        sim = sims_by_width[bw]
        tgt = max(0, len(sim.snapshots) // 2)
        plot_room_snapshot(sim, tgt, ax, f"Bottleneck width={bw}")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_evacuation_curves(curves: List[tuple[np.ndarray, np.ndarray, str]], output_path: Path) -> None:
    apply_base_style()
    palette = ["#2196F3", "#FF9800", "#4CAF50", "#E53935"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for idx, (t_axis, frac, label) in enumerate(curves):
        ax.plot(t_axis, frac, lw=2.0, color=palette[idx % len(palette)], label=label)
    ax.set_xlabel("Time (MC steps)")
    ax.set_ylabel("Fraction remaining inside N(t)/N0")
    ax.set_title("Evacuation Curves - N(t)/N0", fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
