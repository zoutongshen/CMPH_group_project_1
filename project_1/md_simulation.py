"""
Molecular Dynamics Simulation of Argon Atoms

This module implements an MD simulation using the Lennard-Jones potential
with periodic boundary conditions, the minimum image convention, and the
Velocity-Verlet integration algorithm for energy conservation.

Author: CMPH 2026 Project 1
Date: February 2026
"""

import argparse
import numpy as np
from typing import Tuple
from numba import njit


@njit
def lennard_jones_potential(distance: float, epsilon: float = 1.0, sigma: float = 1.0) -> float:
    """
    Calculate Lennard-Jones potential energy for a given distance.

    U(r) = 4*epsilon*[(sigma/r)^12 - (sigma/r)^6]

    Args:
        distance: Distance between two particles
        epsilon: LJ energy parameter (default: 1.0 in reduced units)
        sigma: LJ length parameter (default: 1.0 in reduced units)

    Returns:
        Potential energy at the given distance
    """
    sigma_over_r = sigma / distance
    return 4 * epsilon * (sigma_over_r**12 - sigma_over_r**6)


@njit
def lennard_jones_force_magnitude(distance: float, epsilon: float = 1.0, sigma: float = 1.0) -> float:
    """
    Calculate magnitude of Lennard-Jones force from the potential.

    Force is F = -dU/dr, where U(r) = 4*epsilon*[(sigma/r)^12 - (sigma/r)^6]
    This gives: F = 24*epsilon/r * [2*(sigma/r)^12 - (sigma/r)^6]

    Args:
        distance: Distance between two particles
        epsilon: LJ energy parameter (default: 1.0 in reduced units)
        sigma: LJ length parameter (default: 1.0 in reduced units)

    Returns:
        Magnitude of force at the given distance
    """
    sigma_over_r = sigma / distance
    return 24 * epsilon / distance * (2 * sigma_over_r**12 - sigma_over_r**6)


@njit
def _build_cell_list(positions, box_size, r_cutoff):
    """
    Build a cell list for fast neighbor lookup.

    Divides the simulation box into cells of size >= r_cutoff. Each particle is
    assigned to a cell based on its position. Returns a head/next linked-list
    representation for iterating over particles in each cell.

    Args:
        positions: Array of shape (n_particles, 3) with particle positions
        box_size: Size of the periodic simulation box
        r_cutoff: Interaction cutoff distance (determines cell size)

    Returns:
        Tuple of (head, next_particle, n_cells_per_side)
        - head: Array of shape (n_total_cells,), first particle in each cell (-1 if empty)
        - next_particle: Array of shape (n_particles,), next particle in same cell (-1 if last)
        - n_cells_per_side: Number of cells along each axis
    """
    n_cells_per_side = max(int(box_size / r_cutoff), 3)
    cell_size = box_size / n_cells_per_side
    n_total_cells = n_cells_per_side ** 3
    n_particles = positions.shape[0]

    head = np.full(n_total_cells, -1, dtype=np.int64)
    next_particle = np.full(n_particles, -1, dtype=np.int64)

    for i in range(n_particles):
        cx = int(positions[i, 0] / cell_size) % n_cells_per_side
        cy = int(positions[i, 1] / cell_size) % n_cells_per_side
        cz = int(positions[i, 2] / cell_size) % n_cells_per_side
        cell_idx = cx * n_cells_per_side**2 + cy * n_cells_per_side + cz
        next_particle[i] = head[cell_idx]
        head[cell_idx] = i

    return head, next_particle, n_cells_per_side


@njit
def _forces_and_potential_cell_list(positions, box_size, r_cutoff,
                                    epsilon, sigma):
    """
    Compute forces, potential energy, and virial sum using cell lists.

    Instead of looping over all N*(N-1)/2 pairs, only pairs within neighboring
    cells are checked. For short-range potentials with r_cutoff << box_size this
    reduces the cost from O(N^2) to O(N).

    Args:
        positions: Array of shape (n_particles, 3) with particle positions
        box_size: Size of the periodic simulation box
        r_cutoff: Interaction cutoff distance
        epsilon: LJ energy parameter
        sigma: LJ length parameter

    Returns:
        Tuple of (forces, total_potential, virial_sum)
    """
    n_particles = positions.shape[0]
    forces = np.zeros((n_particles, 3))
    total_potential = 0.0
    virial_sum = 0.0

    head, next_particle, n_cells_per_side = _build_cell_list(
        positions, box_size, r_cutoff)

    half_box = box_size / 2.0
    r_cutoff_sq = r_cutoff * r_cutoff

    for cx in range(n_cells_per_side):
        for cy in range(n_cells_per_side):
            for cz in range(n_cells_per_side):
                cell_a = cx * n_cells_per_side**2 + cy * n_cells_per_side + cz

                # Loop over 27 neighboring cells (including self)
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        for dz in range(-1, 2):
                            nx = (cx + dx) % n_cells_per_side
                            ny = (cy + dy) % n_cells_per_side
                            nz = (cz + dz) % n_cells_per_side
                            cell_b = nx * n_cells_per_side**2 + ny * n_cells_per_side + nz

                            # Avoid double-counting: only process cell_b >= cell_a
                            if cell_b < cell_a:
                                continue

                            i = head[cell_a]
                            while i != -1:
                                if cell_a == cell_b:
                                    j = next_particle[i]
                                else:
                                    j = head[cell_b]

                                while j != -1:
                                    d0 = positions[i, 0] - positions[j, 0]
                                    d1 = positions[i, 1] - positions[j, 1]
                                    d2 = positions[i, 2] - positions[j, 2]

                                    # Minimum image convention
                                    if d0 > half_box:
                                        d0 -= box_size
                                    elif d0 < -half_box:
                                        d0 += box_size
                                    if d1 > half_box:
                                        d1 -= box_size
                                    elif d1 < -half_box:
                                        d1 += box_size
                                    if d2 > half_box:
                                        d2 -= box_size
                                    elif d2 < -half_box:
                                        d2 += box_size

                                    dist_sq = d0*d0 + d1*d1 + d2*d2

                                    if dist_sq < r_cutoff_sq and dist_sq > 1e-4:
                                        distance = np.sqrt(dist_sq)
                                        total_potential += lennard_jones_potential(
                                            distance, epsilon, sigma)
                                        force_mag = lennard_jones_force_magnitude(
                                            distance, epsilon, sigma)

                                        virial_sum += -force_mag * distance

                                        fx = force_mag * d0 / distance
                                        fy = force_mag * d1 / distance
                                        fz = force_mag * d2 / distance
                                        forces[i, 0] += fx
                                        forces[i, 1] += fy
                                        forces[i, 2] += fz
                                        forces[j, 0] -= fx
                                        forces[j, 1] -= fy
                                        forces[j, 2] -= fz

                                    j = next_particle[j]

                                i = next_particle[i]

    virial_sum *= 0.5
    return forces, total_potential, virial_sum


# Cutoff distance for LJ interactions (standard choice: 2.5 sigma)
LJ_CUTOFF = 2.5


def forces_and_potential_bruteforce(positions: np.ndarray, box_size: float,
                                    epsilon: float = 1.0, sigma: float = 1.0) -> Tuple[np.ndarray, float, float]:
    """
    Compute forces, total potential energy, and virial sum from Lennard-Jones interactions.

    Brute-force O(N^2) pair loop over all particles (no cutoff).
    Uses the minimum image convention for periodic boundary conditions.

    The virial sum W = (1/2) * sum_i sum_{j>i} r_ij * dU/dr_ij enters the pressure via:
        mP / (k_B T rho) = 1 - W / (3 N k_B T)

    Args:
        positions: Array of shape (n_particles, dimensions) with particle positions
        box_size: Size of the periodic simulation box
        epsilon: LJ energy parameter (default: 1.0 in reduced units)
        sigma: LJ length parameter (default: 1.0 in reduced units)

    Returns:
        Tuple of (forces, total_potential_energy, virial_sum)
        - forces: Array of shape (n_particles, dimensions)
        - total_potential_energy: Float, sum of all pairwise potentials
        - virial_sum: Float, (1/2) * sum_ij r_ij * dU/dr_ij
    """
    n_particles = positions.shape[0]
    forces = np.zeros_like(positions)
    total_potential = 0.0
    virial_sum = 0.0

    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            delta = positions[i] - positions[j]
            delta = (delta + box_size / 2) % box_size - box_size / 2
            distance = np.linalg.norm(delta)

            if distance < 0.01 * sigma:
                continue

            total_potential += lennard_jones_potential(distance, epsilon, sigma)
            force_mag = lennard_jones_force_magnitude(distance, epsilon, sigma)

            # r * dU/dr = -force_mag * distance  (F = -dU/dr, so dU/dr = -force_mag)
            virial_sum += -force_mag * distance

            force_vector = force_mag * delta / distance
            forces[i] += force_vector
            forces[j] -= force_vector

    # The (1/2) factor from the pressure formula convention
    virial_sum *= 0.5

    return forces, total_potential, virial_sum


def forces_and_potential_cell_list(positions: np.ndarray, box_size: float,
                                   epsilon: float = 1.0, sigma: float = 1.0) -> Tuple[np.ndarray, float, float]:
    """
    Compute forces, total potential energy, and virial sum from Lennard-Jones interactions.

    Uses a cell-list algorithm with Numba JIT compilation for O(N) scaling.
    Only pairs within r_cutoff = 2.5 sigma are considered, matching the standard
    truncated LJ potential. The minimum image convention is applied for periodic
    boundary conditions.

    The virial sum W = (1/2) * sum_i sum_{j>i} r_ij * dU/dr_ij enters the pressure via:
        mP / (k_B T rho) = 1 - W / (3 N k_B T)

    Args:
        positions: Array of shape (n_particles, dimensions) with particle positions
        box_size: Size of the periodic simulation box
        epsilon: LJ energy parameter (default: 1.0 in reduced units)
        sigma: LJ length parameter (default: 1.0 in reduced units)

    Returns:
        Tuple of (forces, total_potential_energy, virial_sum)
        - forces: Array of shape (n_particles, dimensions)
        - total_potential_energy: Float, sum of all pairwise potentials
        - virial_sum: Float, (1/2) * sum_ij r_ij * dU/dr_ij
    """
    r_cutoff = LJ_CUTOFF * sigma
    return _forces_and_potential_cell_list(positions, box_size, r_cutoff,
                                          epsilon, sigma)


# Default method — overridden by set_force_method()
forces_and_potential = forces_and_potential_bruteforce


def set_force_method(use_cell_list: bool):
    """Switch between brute-force and cell-list force computation globally."""
    global forces_and_potential
    if use_cell_list:
        forces_and_potential = forces_and_potential_cell_list
    else:
        forces_and_potential = forces_and_potential_bruteforce


def apply_periodic_boundaries(positions: np.ndarray, box_size: float) -> np.ndarray:
    """
    Apply periodic boundary conditions to particle positions.
    
    If a particle leaves the box, it re-enters from the opposite side.
    
    Args:
        positions: Array of shape (n_particles, dimensions) with particle positions
        box_size: Size of the periodic simulation box
    
    Returns:
        Wrapped positions within [0, box_size)
    """
    return positions % box_size


def velocity_verlet_positions(positions: np.ndarray, velocities: np.ndarray,
                              forces: np.ndarray, dt: float,
                              mass: float = 1.0) -> np.ndarray:
    """
    Velocity Verlet position update (first half of the algorithm).

    x(t+dt) = x(t) + v(t)*dt + dt^2/(2m) * F(t)

    Args:
        positions: Current positions
        velocities: Current velocities
        forces: Current forces on all particles
        dt: Time step
        mass: Particle mass (default: 1.0 in reduced units)

    Returns:
        Updated positions at time t+dt
    """
    return positions + velocities * dt + 0.5 * forces / mass * dt**2


def velocity_verlet_velocities(velocities: np.ndarray, forces_old: np.ndarray,
                               forces_new: np.ndarray, dt: float,
                               mass: float = 1.0) -> np.ndarray:
    """
    Velocity Verlet velocity update (second half of the algorithm).

    v(t+dt) = v(t) + dt/(2m) * [F(t) + F(t+dt)]

    Args:
        velocities: Current velocities
        forces_old: Forces at time t
        forces_new: Forces at time t+dt (computed from updated positions)
        dt: Time step
        mass: Particle mass (default: 1.0 in reduced units)

    Returns:
        Updated velocities at time t+dt
    """
    return velocities + 0.5 * dt / mass * (forces_old + forces_new)


def fcc_lattice(n_cells: int, density: float) -> Tuple[np.ndarray, float]:
    """
    Place particles on a face-centered cubic (FCC) lattice.

    Each FCC unit cell contains 4 atoms. A supercell of n_cells x n_cells x n_cells
    units gives N = 4 * n_cells^3 particles (108 for n_cells=3).
    The box size is derived from the desired number density rho = N / L^3.

    Args:
        n_cells: Number of unit cells along each axis (use 3 for N=108)
        density: Number density rho = N / V in reduced units

    Returns:
        Tuple of (positions, box_size)
        - positions: Array of shape (N, 3) with particle positions
        - box_size: Derived simulation box side length
    """
    # Basis vectors of the FCC unit cell (fractional coordinates)
    fcc_basis = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ])

    n_particles = 4 * n_cells**3
    box_size = (n_particles / density) ** (1.0 / 3.0)
    lattice_constant = box_size / n_cells

    positions = []
    for ix in range(n_cells):
        for iy in range(n_cells):
            for iz in range(n_cells):
                corner = np.array([ix, iy, iz], dtype=float)
                for basis in fcc_basis:
                    positions.append((corner + basis) * lattice_constant)

    return np.array(positions), box_size


def rescale_velocities(velocities: np.ndarray, temperature: float) -> np.ndarray:
    """
    Rescale velocities to match a target temperature via the equipartition theorem.

    In reduced units (k_B=1, m=1) the target kinetic energy is
        E_kin^target = (N - 1) * 3/2 * T
    and the rescaling factor is
        lambda = sqrt( (N-1) * 3 * T / sum(v^2) )

    The N-1 factor accounts for the conserved total momentum, which removes
    one degree of freedom.

    Args:
        velocities: Array of shape (n_particles, 3)
        temperature: Target temperature in reduced units

    Returns:
        Rescaled velocities of the same shape
    """
    n_particles = velocities.shape[0]
    v_sq_sum = np.sum(velocities**2)
    if v_sq_sum == 0.0:
        return velocities
    rescale_factor = np.sqrt((n_particles - 1) * 3.0 * temperature / v_sq_sum)
    return rescale_factor * velocities


def equilibrate(positions: np.ndarray, velocities: np.ndarray,
                box_size: float, temperature: float,
                n_equil_steps: int = 200, n_rescale: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drive the system toward thermal equilibrium via repeated MD + velocity rescaling.

    The system is evolved for n_equil_steps time steps, then velocities are
    rescaled to the target temperature. This cycle is repeated n_rescale times.
    Typical usage before the production run.

    Args:
        positions: Initial positions, shape (n_particles, 3)
        velocities: Initial velocities, shape (n_particles, 3)
        box_size: Simulation box side length
        temperature: Target temperature in reduced units
        n_equil_steps: MD steps between each rescaling event (default: 200)
        n_rescale: Number of rescaling cycles (default: 5)

    Returns:
        Tuple of (positions, velocities) after equilibration
    """
    forces, _, _ = forces_and_potential(positions, box_size)

    for cycle in range(n_rescale):
        for _ in range(n_equil_steps):
            positions = velocity_verlet_positions(positions, velocities, forces, dt=0.001)
            positions = apply_periodic_boundaries(positions, box_size)
            forces_new, _, _ = forces_and_potential(positions, box_size)
            velocities = velocity_verlet_velocities(velocities, forces, forces_new, dt=0.001)
            forces = forces_new

        velocities = rescale_velocities(velocities, temperature)
        current_temp = np.sum(velocities**2) / (3.0 * (len(velocities) - 1))
        print(f"  Equilibration cycle {cycle + 1}/{n_rescale}: T = {current_temp:.4f} (target {temperature})")

    return positions, velocities


def initialize_particles(n_particles: int, box_size: float,
                        temperature: float, dimensions: int = 2,
                        min_distance: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Initialize particle positions and velocities.
    
    Positions are randomly distributed in the box with a minimum separation
    to avoid particles starting too close (which causes huge forces).
    Velocities are drawn from Maxwell-Boltzmann distribution and
    shifted to have zero total momentum.
    
    Args:
        n_particles: Number of particles
        box_size: Size of simulation box
        temperature: Initial temperature (in reduced units)
        dimensions: Number of spatial dimensions (2 or 3)
        min_distance: Minimum allowed distance between particles (default: 1.0 = sigma)
    
    Returns:
        Tuple of (positions, velocities)
    """
    positions = np.zeros((n_particles, dimensions))

    for i in range(n_particles):
        max_attempts = 1000
        for attempt in range(max_attempts):
            new_pos = np.random.uniform(0, box_size, size=dimensions)
            too_close = False
            for j in range(i):
                delta = new_pos - positions[j]
                delta = (delta + box_size / 2) % box_size - box_size / 2
                if np.linalg.norm(delta) < min_distance:
                    too_close = True
                    break
            if not too_close:
                positions[i] = new_pos
                break
        else:
            # Placement failed: dense packing may require a larger box or fewer particles
            print(f"Warning: Could not place particle {i} with min_distance={min_distance}")
            print(f"         Using last attempted position. Consider larger box or fewer particles.")
            positions[i] = new_pos

    velocities = np.random.normal(0, np.sqrt(temperature), size=(n_particles, dimensions))
    velocities -= np.mean(velocities, axis=0)
    
    return positions, velocities


def initialize_collision_course(box_size: float, dimensions: int = 3,
                                separation: float = 3.0, speed: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Initialize 2 particles on a head-on collision course along the x-axis.

    Particles are placed symmetrically about the box center, moving toward each
    other with equal and opposite velocities (zero total momentum by construction).

    Args:
        box_size: Size of the simulation box
        dimensions: Number of spatial dimensions (2 or 3)
        separation: Initial distance between particles (default: 3.0 sigma)
        speed: Speed of each particle (default: 1.0)

    Returns:
        Tuple of (positions, velocities), each of shape (2, dimensions)
    """
    center = box_size / 2.0
    positions = np.zeros((2, dimensions))
    velocities = np.zeros((2, dimensions))

    # Place particles along x-axis, centered in box
    positions[0, 0] = center - separation / 2.0
    positions[1, 0] = center + separation / 2.0

    # Center other coordinates in box
    for dim in range(1, dimensions):
        positions[0, dim] = center
        positions[1, dim] = center

    # Move toward each other along x-axis
    velocities[0, 0] = +speed
    velocities[1, 0] = -speed

    return positions, velocities


def kinetic_energy(velocities: np.ndarray, mass: float = 1.0) -> float:
    """
    Total kinetic energy of the system.
    
    KE = (1/2) * m * sum(v^2)
    
    Args:
        velocities: Array of shape (n_particles, dimensions)
        mass: Particle mass (default: 1.0 in reduced units)
    
    Returns:
        Total kinetic energy
    """
    return 0.5 * mass * np.sum(velocities**2)


@njit
def _pair_correlation_counts(positions, box_size, n_bins, r_max):
    """
    Histogram pairwise distances using cell lists for O(N) scaling.

    Only pairs within r_max are binned, using a cell-list to avoid the full
    N*(N-1)/2 loop. The minimum image convention handles periodic boundaries.

    Args:
        positions: Array of shape (n_particles, 3) with particle positions
        box_size: Simulation box side length
        n_bins: Number of histogram bins
        r_max: Maximum distance to consider

    Returns:
        counts: Array of shape (n_bins,) with pair counts per bin
    """
    counts = np.zeros(n_bins)
    dr = r_max / n_bins
    half_box = box_size / 2.0
    r_max_sq = r_max * r_max

    head, next_particle, n_cells_per_side = _build_cell_list(
        positions, box_size, r_max)

    for cx in range(n_cells_per_side):
        for cy in range(n_cells_per_side):
            for cz in range(n_cells_per_side):
                cell_a = cx * n_cells_per_side**2 + cy * n_cells_per_side + cz

                for dx_off in range(-1, 2):
                    for dy_off in range(-1, 2):
                        for dz_off in range(-1, 2):
                            nx = (cx + dx_off) % n_cells_per_side
                            ny = (cy + dy_off) % n_cells_per_side
                            nz = (cz + dz_off) % n_cells_per_side
                            cell_b = nx * n_cells_per_side**2 + ny * n_cells_per_side + nz

                            if cell_b < cell_a:
                                continue

                            i = head[cell_a]
                            while i != -1:
                                if cell_a == cell_b:
                                    j = next_particle[i]
                                else:
                                    j = head[cell_b]

                                while j != -1:
                                    d0 = positions[i, 0] - positions[j, 0]
                                    d1 = positions[i, 1] - positions[j, 1]
                                    d2 = positions[i, 2] - positions[j, 2]

                                    if d0 > half_box:
                                        d0 -= box_size
                                    elif d0 < -half_box:
                                        d0 += box_size
                                    if d1 > half_box:
                                        d1 -= box_size
                                    elif d1 < -half_box:
                                        d1 += box_size
                                    if d2 > half_box:
                                        d2 -= box_size
                                    elif d2 < -half_box:
                                        d2 += box_size

                                    dist_sq = d0*d0 + d1*d1 + d2*d2

                                    if dist_sq < r_max_sq:
                                        distance = np.sqrt(dist_sq)
                                        bin_idx = int(distance / dr)
                                        if bin_idx < n_bins:
                                            counts[bin_idx] += 1

                                    j = next_particle[j]

                                i = next_particle[i]

    return counts


def pair_correlation_bruteforce(positions: np.ndarray, box_size: float,
                                n_bins: int = 100, r_max: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the pair correlation function g(r) for a single configuration.

    Brute-force O(N^2) pair loop. Makes a histogram of all pairwise distances,
    then normalises by the expected count in each shell for a homogeneous system:
        g(r) = (2V / N(N-1)) * <n(r)> / (4 pi r^2 dr)

    Args:
        positions: Array of shape (n_particles, 3) with particle positions
        box_size: Simulation box side length
        n_bins: Number of histogram bins (default: 100)
        r_max: Maximum distance to consider; defaults to box_size / 2

    Returns:
        Tuple of (r_centres, g_r)
        - r_centres: Mid-points of each distance bin
        - g_r: Pair correlation function values
    """
    if r_max is None:
        r_max = box_size / 2.0

    n_particles = positions.shape[0]
    volume = box_size**3
    dr = r_max / n_bins
    counts = np.zeros(n_bins)

    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            delta = positions[i] - positions[j]
            delta = (delta + box_size / 2) % box_size - box_size / 2
            distance = np.linalg.norm(delta)
            if distance < r_max:
                bin_idx = int(distance / dr)
                if bin_idx < n_bins:
                    counts[bin_idx] += 1

    r_centres = (np.arange(n_bins) + 0.5) * dr
    shell_volumes = 4 * np.pi * r_centres**2 * dr
    norm = 2 * volume / (n_particles * (n_particles - 1))
    g_r = norm * counts / shell_volumes

    return r_centres, g_r


def pair_correlation_cell_list(positions: np.ndarray, box_size: float,
                               n_bins: int = 100, r_max: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the pair correlation function g(r) for a single configuration.

    Uses a cell-list algorithm with Numba JIT for O(N) histogram accumulation.
    Normalises by the expected count in each shell for a homogeneous system:
        g(r) = (2V / N(N-1)) * <n(r)> / (4 pi r^2 dr)

    Args:
        positions: Array of shape (n_particles, 3) with particle positions
        box_size: Simulation box side length
        n_bins: Number of histogram bins (default: 100)
        r_max: Maximum distance to consider; defaults to box_size / 2

    Returns:
        Tuple of (r_centres, g_r)
        - r_centres: Mid-points of each distance bin
        - g_r: Pair correlation function values
    """
    if r_max is None:
        r_max = box_size / 2.0

    n_particles = positions.shape[0]
    volume = box_size**3
    dr = r_max / n_bins

    counts = _pair_correlation_counts(positions, box_size, n_bins, r_max)

    r_centres = (np.arange(n_bins) + 0.5) * dr
    shell_volumes = 4 * np.pi * r_centres**2 * dr
    norm = 2 * volume / (n_particles * (n_particles - 1))
    g_r = norm * counts / shell_volumes

    return r_centres, g_r


# Default method — overridden by set_pair_correlation_method()
pair_correlation = pair_correlation_bruteforce


def set_pair_correlation_method(use_cell_list: bool):
    """Switch between brute-force and cell-list g(r) computation globally."""
    global pair_correlation
    if use_cell_list:
        pair_correlation = pair_correlation_cell_list
    else:
        pair_correlation = pair_correlation_bruteforce


def pressure(virial_sum: float, n_particles: int,
             temperature: float, density: float) -> float:
    """
    Compute pressure from the virial theorem (reduced units, k_B = m = 1).

        mP / (k_B T rho) = 1 - W / (3 N k_B T)
    =>  P = rho * T * (1 - virial_sum / (3 * N * T))

    Args:
        virial_sum: (1/2) * sum_ij r_ij * dU/dr_ij from forces_and_potential
        n_particles: Number of particles N
        temperature: System temperature (reduced units)
        density: Number density rho = N / V

    Returns:
        Pressure in reduced units
    """
    return density * temperature * (1.0 - virial_sum / (3.0 * n_particles * temperature))


def run_simulation(n_particles: int, box_size: float, n_steps: int,
                   dt: float, temperature: float = 1.0,
                   dimensions: int = 3, track_energy: bool = True,
                   collect_observables: bool = False,
                   obs_interval: int = 10,
                   initial_positions: np.ndarray = None,
                   initial_velocities: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run molecular dynamics simulation.

    Args:
        n_particles: Number of particles to simulate
        box_size: Size of the cubic/square simulation box
        n_steps: Number of time steps to simulate
        dt: Time step size
        temperature: Initial temperature (used only when generating random initial conditions)
        dimensions: Number of spatial dimensions (2 or 3)
        track_energy: Whether to track and return energy values
        collect_observables: Whether to accumulate g(r) and virial for pressure
        obs_interval: Collect observables every this many steps (default: 10)
        initial_positions: Optional pre-set positions of shape (n_particles, dimensions).
                          If None, positions are randomly initialized.
        initial_velocities: Optional pre-set velocities of shape (n_particles, dimensions).
                           If None, velocities are drawn from Maxwell-Boltzmann distribution.

    Returns:
        Tuple of (trajectories, energies, observables)
        - trajectories: Array of shape (n_steps, n_particles, dimensions)
        - energies: Array of shape (n_steps, 3) with [KE, PE, Total], or None
        - observables: dict with keys 'r', 'g_r', 'virial_values' if collect_observables,
                       else None
    """
    if initial_positions is not None and initial_velocities is not None:
        positions = initial_positions.copy()
        velocities = initial_velocities.copy()
    else:
        positions, velocities = initialize_particles(n_particles, box_size, temperature,
                                                     dimensions, min_distance=1.5)

    trajectories = np.zeros((n_steps, n_particles, dimensions))
    energies = np.zeros((n_steps, 3)) if track_energy else None

    # Accumulators for observables
    g_r_sum = None
    r_centres = None
    virial_values = []

    forces, potential_energy, virial = forces_and_potential(positions, box_size)

    for step in range(n_steps):
        trajectories[step] = positions

        if track_energy:
            ke = kinetic_energy(velocities)
            energies[step] = [ke, potential_energy, ke + potential_energy]

        positions = velocity_verlet_positions(positions, velocities, forces, dt)
        positions = apply_periodic_boundaries(positions, box_size)
        forces_new, potential_energy, virial = forces_and_potential(positions, box_size)
        velocities = velocity_verlet_velocities(velocities, forces, forces_new, dt)
        forces = forces_new

        if collect_observables and (step % obs_interval == 0):
            r_centres, g_r = pair_correlation(positions, box_size)
            if g_r_sum is None:
                g_r_sum = g_r
            else:
                g_r_sum += g_r
            virial_values.append(virial)

        if (step + 1) % 100 == 0:
            if track_energy:
                print(f"Step {step + 1}/{n_steps}: KE={energies[step, 0]:.3f}, "
                      f"PE={energies[step, 1]:.3f}, Total={energies[step, 2]:.3f}")
            else:
                print(f"Step {step + 1}/{n_steps} completed")

    observables = None
    if collect_observables and g_r_sum is not None:
        n_samples = len(virial_values)
        observables = {
            'r': r_centres,
            'g_r': g_r_sum / n_samples,
            'virial_values': np.array(virial_values),
        }

    return trajectories, energies, observables


def run_phase(density: float, temperature: float, n_cells: int = 3,
              n_steps: int = 5000, dt: float = 0.001) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Run a single FCC-lattice simulation for a given density and temperature.

    Equilibrates first, then collects g(r) and virial pressure during production.

    Args:
        density: Number density in reduced units
        temperature: Temperature in reduced units
        n_cells: FCC supercell size (default 3 → 108 particles)
        n_steps: Production steps (default: 5000)
        dt: Time step (default: 0.001)

    Returns:
        Tuple of (mean_pressure, std_pressure, r_centres, g_r)
    """
    positions, box_size = fcc_lattice(n_cells, density)
    n_particles = len(positions)
    velocities = np.random.normal(0, np.sqrt(temperature), size=(n_particles, 3))
    velocities -= np.mean(velocities, axis=0)

    positions, velocities = equilibrate(positions, velocities, box_size, temperature)

    _, _, observables = run_simulation(
        n_particles, box_size, n_steps, dt,
        dimensions=3, track_energy=False,
        collect_observables=True, obs_interval=10,
        initial_positions=positions, initial_velocities=velocities)

    virial_values = observables['virial_values']
    pressures = np.array([pressure(v, n_particles, temperature, density) for v in virial_values])
    return pressures.mean(), pressures.std(), observables['r'], observables['g_r']


def main():
    """
    Main function to run the simulation.

    Use --collision for a 2-particle collision scenario.
    Use --density / --temperature for a single FCC run.
    Use --phase {gas,liquid,solid,all} for the lecture-5 final milestone.
    """
    parser = argparse.ArgumentParser(description="Molecular Dynamics Simulation")
    parser.add_argument("--collision", action="store_true",
                        help="Run 2-particle collision course scenario")
    parser.add_argument("--density", type=float, default=None,
                        help="Run 108-particle FCC simulation at given number density")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Target temperature in reduced units (used with --density, default: 1.0)")
    parser.add_argument("--phase", choices=["gas", "liquid", "solid", "all"], default=None,
                        help="Run phase study (gas/liquid/solid or all three)")
    parser.add_argument("--n-runs", type=int, default=10,
                        help="Number of independent runs for error estimation (default: 10)")
    parser.add_argument("--n-cells", type=int, default=3,
                        help="FCC supercell size; N = 4*n_cells^3 particles (default: 3 \u2192 108)")
    parser.add_argument("--bonus", action="store_true",
                        help="Use cell-list + Numba O(N) algorithm (bonus point)")
    args = parser.parse_args()

    # Switch to cell-list methods when --bonus is used
    if args.bonus:
        set_force_method(True)
        set_pair_correlation_method(True)

    suffix = "_bonus" if args.bonus else ""

    # ------------------------------------------------------------------
    # Phase study (Lecture 5 final milestone)
    # ------------------------------------------------------------------
    if args.phase is not None:
        phase_params = {
            "gas":    {"density": 0.3, "temperature": 3.0},
            "liquid": {"density": 0.8, "temperature": 1.0},
            "solid":  {"density": 1.2, "temperature": 0.5},
        }
        phases = list(phase_params.keys()) if args.phase == "all" else [args.phase]

        for phase in phases:
            rho = phase_params[phase]["density"]
            temp = phase_params[phase]["temperature"]
            n_particles = 4 * args.n_cells**3
            print(f"\n=== Phase: {phase.upper()}  rho={rho}  T={temp}  N={n_particles} ===")

            all_pressures = []
            g_r_sum = None
            r_centres = None

            for run in range(args.n_runs):
                print(f"  Run {run + 1}/{args.n_runs}")
                p_mean, _, r, g_r = run_phase(rho, temp, n_cells=args.n_cells)
                all_pressures.append(p_mean)
                g_r_sum = g_r if g_r_sum is None else g_r_sum + g_r
                r_centres = r

            all_pressures = np.array(all_pressures)
            g_r_avg = g_r_sum / args.n_runs

            print(f"\n  Pressure: {all_pressures.mean():.4f} ± "
                  f"{all_pressures.std() / np.sqrt(args.n_runs):.4f} (std of mean)")

            np.save(f'data/g_r_{phase}{suffix}.npy', np.column_stack([r_centres, g_r_avg]))
            np.save(f'data/pressure_{phase}{suffix}.npy', all_pressures)
            print(f"  Saved data/g_r_{phase}{suffix}.npy and data/pressure_{phase}{suffix}.npy")

        return

    # ------------------------------------------------------------------
    # Single FCC run
    # ------------------------------------------------------------------
    if args.density is not None:
        n_cells = 3
        n_steps = 5000
        dt = 0.001

        positions, box_size = fcc_lattice(n_cells, args.density)
        n_particles = len(positions)
        velocities = np.random.normal(0, np.sqrt(args.temperature), size=(n_particles, 3))
        velocities -= np.mean(velocities, axis=0)

        print(f"Starting MD simulation (FCC lattice)...")
        print(f"Parameters: {n_particles} particles, density {args.density:.4f}, "
              f"box size {box_size:.4f}")
        print(f"Temperature: {args.temperature}, time steps: {n_steps}, dt = {dt}")
        print()
        print("Equilibrating...")
        positions, velocities = equilibrate(positions, velocities, box_size, args.temperature)
        print()

        trajectories, energies, _ = run_simulation(
            n_particles, box_size, n_steps, dt,
            dimensions=3, track_energy=True,
            initial_positions=positions, initial_velocities=velocities)

    # ------------------------------------------------------------------
    # Collision course
    # ------------------------------------------------------------------
    elif args.collision:
        n_particles = 2
        box_size = 10
        n_steps = 10000
        dt = 0.001
        dimensions = 3

        positions, velocities = initialize_collision_course(box_size, dimensions)

        print("Starting MD simulation (collision course)...")
        print(f"Parameters: {n_particles} particles, box size {box_size}")
        print(f"Time steps: {n_steps}, dt = {dt}")
        print()

        trajectories, energies, _ = run_simulation(
            n_particles, box_size, n_steps, dt,
            dimensions=dimensions, track_energy=True,
            initial_positions=positions, initial_velocities=velocities)

    # ------------------------------------------------------------------
    # Default small simulation
    # ------------------------------------------------------------------
    else:
        n_particles = 15
        box_size = 6
        n_steps = 5000
        dt = 0.001
        temperature = 1.0
        dimensions = 3

        print("Starting MD simulation...")
        print(f"Parameters: {n_particles} particles, box size {box_size}")
        print(f"Time steps: {n_steps}, dt = {dt}")
        print()

        trajectories, energies, _ = run_simulation(
            n_particles, box_size, n_steps, dt,
            temperature, dimensions, track_energy=True)

    np.save(f'data/trajectories{suffix}.npy', trajectories)
    if energies is not None:
        np.save(f'data/energies{suffix}.npy', energies)

    print()
    print("Simulation complete!")
    print(f"Trajectories saved to 'data/trajectories{suffix}.npy' with shape: {trajectories.shape}")
    if energies is not None:
        print(f"Energies saved to 'data/energies{suffix}.npy' with shape: {energies.shape}")
        print(f"Final energy - KE: {energies[-1, 0]:.3f}, PE: {energies[-1, 1]:.3f}, "
              f"Total: {energies[-1, 2]:.3f}")
    print("Run 'python visualize.py' to visualize the results.")
    print("Run 'python plot_energies.py' to plot energy evolution.")


if __name__ == "__main__":
    main()
