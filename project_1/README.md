# Project 1: Molecular Dynamics Simulation of Argon

## Overview

This project implements a Molecular Dynamics (MD) simulation of Argon atoms using the Lennard-Jones potential. The simulation can explore different phases of matter (solid, liquid, gas) by varying temperature and density, compute pair correlation functions g(r), and measure pressure via the virial theorem.

## Files

- `md_simulation.py`: Main simulation code with MD integration, FCC lattice initialization, equilibration, pair correlation, and pressure computation
- `plot_energies.py`: Script to plot energy evolution and compare time-step effects
- `plot_phases.py`: Script to plot phase study results (g(r) and pressure bar charts)
- `visualize.py`: Script to visualize and animate saved trajectories (2D/3D)
- `README.md`: This file

## How to Run

### Default simulation (15 particles, random positions, 3D):

```bash
python md_simulation.py
```

### Collision course (2 particles, head-on):

```bash
python md_simulation.py --collision
```

### Single FCC lattice run (108 particles at given density):

```bash
python md_simulation.py --density 0.8 --temperature 1.0
```

### Phase study (gas, liquid, solid):

```bash
python md_simulation.py --phase all
python md_simulation.py --phase gas
python md_simulation.py --phase liquid --n-runs 20
```

Runs multiple independent simulations per phase for error estimation. Default: 10 runs, 108 particles (n_cells=3).

### Bonus: cell-list + Numba O(N) algorithm:

```bash
python md_simulation.py --phase all --bonus
```

Switches force computation and g(r) from brute-force O(N^2) to cell-list O(N) with Numba JIT compilation. Output files get a `_bonus` suffix.

### Plot energy evolution:

```bash
python plot_energies.py
```

Loads `data/energies.npy` and plots kinetic, potential, and total energy vs time.

### Compare time-step effects:

```bash
python plot_energies.py --compare-dt
```

Runs simulations with dt = 0.001, 0.004, 0.01, 0.02, 0.05 using the same initial conditions.

### Plot collision energy exchange:

```bash
python plot_energies.py --collision
```

### Plot phase study results:

```bash
python plot_phases.py
python plot_phases.py --bonus
```

Loads saved g(r) and pressure data from `data/` and produces pair correlation plots and pressure bar charts (reduced and SI units).

### Visualize trajectories:

```bash
python visualize.py
python visualize.py --bonus
```

Creates trajectory plots (2D or 3D) and 3D animations.

## Default Parameters

| Parameter    | Default | Collision | FCC (--density) |
|-------------|---------|-----------|-----------------|
| n_particles | 15      | 2         | 108 (n_cells=3) |
| box_size    | 6       | 10        | derived from density |
| n_steps     | 5000    | 10000     | 5000            |
| dt          | 0.001   | 0.001     | 0.001           |
| temperature | 1.0     | N/A       | 1.0             |
| dimensions  | 3       | 3         | 3               |

### Phase study parameters

| Phase  | Density | Temperature |
|--------|---------|-------------|
| Gas    | 0.3     | 3.0         |
| Liquid | 0.8     | 1.0         |
| Solid  | 1.2     | 0.5         |

## Physics Parameters

**Lennard-Jones potential for Argon:**
- epsilon/k_B = 119.8 K
- sigma = 3.405 Angstrom
- LJ cutoff: 2.5 sigma (used in cell-list mode)

The simulation uses dimensionless (reduced) units where epsilon, sigma, and particle mass are all set to 1.

## Implementation Notes

- Velocity Verlet integration (symplectic, conserves energy)
- FCC lattice initialization with equilibration via velocity rescaling
- Periodic boundary conditions with minimum image convention
- Pair correlation function g(r) computed during production runs
- Pressure from the virial theorem, with error bars from independent runs
- Optional cell-list algorithm with Numba JIT for O(N) scaling (`--bonus`)
- Data saved to `data/`, figures saved to `figures/`
