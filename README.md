# Hard-Core Interacting Random Walkers & Room/Corridor Evacuation Simulation

A modular, reproducible Python simulation framework modeling **multiple interacting random walkers with hard-core volume exclusion** on 2D lattices, spanning equilibrium lattice-gas diffusion and constrained pedestrian evacuation dynamics.

## 1. Overview & Research Questions

1. **Equilibrium Lattice-Gas Diffusion (`src/walker_simulation.py`):**
   - How does steric hard-core exclusion (at most one particle per lattice site) suppress the effective self-diffusion coefficient $D_{\text{eff}}(\rho)$ relative to a free 2D random walker ($D_0 = 1/4$) and the mean-field approximation $D_{\text{MF}}(\rho) = D_0(1 - \rho)$?
   - Does the system preserve normal diffusive scaling $\langle \Delta r^2(\tau) \rangle \propto \tau^{\alpha}$ with $\alpha \approx 1$ at long per-walker times $\tau = t_{\text{MC}} / N$?

2. **Constrained Room & Corridor Evacuation (`src/evacuation.py`):**
   - How does total evacuation time scale with exit door width $w$ under hard-core congestion?
   - How does directional exit bias $\beta \in [0, 1]$ affect collective outflow and bottleneck jamming?
   - How does an internal corridor constriction impact spatial crowd accumulation and remaining-agent decay curves $N(t)/N_0$?

## 2. Physical Model & Algorithms

### 2.1 Random Sequential Monte Carlo on Periodic Lattices
- **State Space:** $N = \lfloor \rho L^2 \rceil$ particles initialized without overlap on an $L \times L$ square lattice with periodic boundary conditions (PBC).
- **Update Rule:** At each elementary MC step, one particle $i \in \{1, \dots, N\}$ and one nearest-neighbor direction $d \in \{\pm \hat{x}, \pm \hat{y}\}$ are sampled uniformly at random. The move is accepted if and only if the target site is unoccupied; otherwise, the particle remains stationary.
- **Periodic Boundary Unwrapping:** Single-frame displacements $\Delta \mathbf{r}_t$ are unwrapped via $\Delta \mathbf{r}_t^{\text{unwrap}} = \Delta \mathbf{r}_t - L \cdot \text{round}(\Delta \mathbf{r}_t / L)$ prior to cumulative summation and MSD evaluation.

### 2.2 Room & Corridor Evacuation Engine
- **Domain Geometries:**
  - `Room`: Rectangular $L_x \times L_y$ enclosure with solid boundary walls and open exit cells at $y = \mathrm{door\_y}$ (`door_positions`).
  - `CorridorRoom`: Narrow corridor with a central horizontal bottleneck constriction at $y = \lfloor L_y / 2 \rfloor$ of width $w_b$.
- **Biased Transition Probabilities:** For an agent at $(x_i, y_i)$, unnormalized directional weights are assigned as $w_{\text{down}} = 1 + 3\beta$ (toward the exit at $y = 0$) and $w_{\text{up}} = w_{\text{left}} = w_{\text{right}} = 1$, with blocked wall directions zeroed out before normalization.

## 3. Repository Structure

```text
hardcore-random-walk-evacuation/
├── README.md                    # Documentation, model formulation, and quickstart
├── requirements.txt             # Python dependencies
├── .gitignore                   # Excludes virtual environments, caches, and generated outputs
├── config/
│   └── config.yaml              # Lattice sizes, densities, MC steps, seeds, and room parameters
├── src/
│   ├── __init__.py
│   ├── walker_simulation.py     # PBC hard-core walker simulation & periodic MSD unwrapping
│   ├── evacuation.py            # Room/CorridorRoom geometry & EvacuationSimulator engine
│   ├── plots.py                 # Publication-style figures for diffusion & evacuation experiments
│   └── pipeline.py              # CLI entry point reading config.yaml and exporting outputs
├── outputs/
│   ├── figures/                 # Generated PNG plots (fig1–fig9)
│   └── tables/                  # Generated summary CSV (diffusion_summary.csv)
└── tests/
    └── test_simulation.py       # Unit tests for exclusion, geometry, and MSD
```

## 4. Quickstart

```bash
git clone https://github.com/<your-username>/hardcore-random-walk-evacuation.git
cd hardcore-random-walk-evacuation

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Execute full diffusion + evacuation simulation pipeline
python -m src.pipeline --config config/config.yaml
```

## 5. Generated Outputs

Running `python -m src.pipeline` produces:
- `outputs/tables/diffusion_summary.csv`: Summary table of $\rho$, $N$, $D_{\text{eff}}$, $D_{\text{eff}}/D_0$, mean-field $1 - \rho$, and linear fit $R^2$.
- `outputs/figures/fig1_msd.png`: Ensemble MSD vs. per-walker time $\tau$ (linear and log-log scales).
- `outputs/figures/fig2_diffusion_vs_density.png`: $D_{\text{eff}}(\rho)$ compared against free diffusion $D_0$ and mean-field $D_0(1 - \rho)$.
- `outputs/figures/fig3_snapshots.png`: Lattice occupancy snapshots across densities and time horizons.
- `outputs/figures/fig4_trajectories.png`: Unwrapped single-walker trajectories.
- `outputs/figures/fig5_evacuation_snapshots.png`: Spatial snapshots of room evacuation over time.
- `outputs/figures/fig6_evacuation_vs_door.png`: Mean evacuation time $\pm 1\,\text{SD}$ vs. exit door width.
- `outputs/figures/fig7_evacuation_vs_bias.png`: Mean evacuation time $\pm 1\,\text{SD}$ vs. directional bias $\beta$.
- `outputs/figures/fig8_corridor_bottleneck.png`: Mid-evacuation crowd accumulation across corridor bottleneck widths.
- `outputs/figures/fig9_evacuation_curves.png`: Normalized remaining-crowd curves $N(t)/N_0$.
