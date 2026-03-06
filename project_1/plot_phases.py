"""
Phase study plots for the Argon MD simulation (Lecture 5 final milestone).

Loads saved g(r) and pressure data from data/ and produces:
  1. Pair correlation functions for gas, liquid, and solid on one figure
  2. Pressure bar chart with error-of-the-mean bars, in both reduced and SI units

Run:
    python plot_phases.py

Author: CMPH 2026 Project 1
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Argon LJ parameters for SI conversion
# ---------------------------------------------------------------------------
SIGMA_SI = 3.4e-10        # m
EPSILON_SI = 1.654e-21    # J  (epsilon / k_B = 120 K)
# Pressure conversion: P_SI = P_reduced * epsilon / sigma^3
PRESSURE_CONV = EPSILON_SI / SIGMA_SI**3   # Pa  (~42 MPa per reduced unit)
PRESSURE_MPA = PRESSURE_CONV / 1e6        # MPa per reduced unit

PHASES = ["gas", "liquid", "solid"]
COLORS = {"gas": "C0", "liquid": "C1", "solid": "C2"}
PHASE_PARAMS = {
    "gas":    {"density": 0.3, "temperature": 3.0},
    "liquid": {"density": 0.8, "temperature": 1.0},
    "solid":  {"density": 1.2, "temperature": 0.5},
}


def load_phase_data(suffix: str = "") -> dict:
    """Load g(r) and pressure arrays for all three phases from data/."""
    data = {}
    for phase in PHASES:
        gr_data = np.load(f"data/g_r_{phase}{suffix}.npy")
        pressures = np.load(f"data/pressure_{phase}{suffix}.npy")
        data[phase] = {
            "r": gr_data[:, 0],
            "g_r": gr_data[:, 1],
            "pressures": pressures,
        }
    return data


def plot_pair_correlation(data: dict, suffix: str = ""):
    """
    Plot g(r) for all three phases on one figure with shared axes.

    Saves to figures/pair_correlation.png
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)

    for ax, phase in zip(axes, PHASES):
        r = data[phase]["r"]
        g_r = data[phase]["g_r"]
        rho = PHASE_PARAMS[phase]["density"]
        temp = PHASE_PARAMS[phase]["temperature"]

        ax.plot(r, g_r, color=COLORS[phase], linewidth=1.5)
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8, label="ideal gas")
        ax.set_xlabel(r"$r$ (reduced units)")
        ax.set_ylabel(r"$g(r)$")
        ax.set_title(f"{phase.capitalize()}\n"
                     r"$\rho$" f"={rho}, T={temp}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Pair Correlation Function g(r) — Three Phases of Argon", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"figures/pair_correlation{suffix}.png", dpi=150)
    print(f"Saved figures/pair_correlation{suffix}.png")
    plt.show()


def plot_pressure(data: dict, suffix: str = ""):
    """
    Bar chart of mean pressure ± std-of-mean for each phase.

    Left y-axis: reduced units. Right y-axis: SI (MPa).
    Saves to figures/pressure.png
    """
    means = np.array([data[p]["pressures"].mean() for p in PHASES])
    n_runs = np.array([len(data[p]["pressures"]) for p in PHASES])
    stderr = np.array([data[p]["pressures"].std() / np.sqrt(n) for p, n in zip(PHASES, n_runs)])

    x = np.arange(len(PHASES))
    bar_colors = [COLORS[p] for p in PHASES]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, means, yerr=stderr, capsize=6,
                  color=bar_colors, alpha=0.8, edgecolor="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([p.capitalize() for p in PHASES], fontsize=12)
    ax.set_ylabel("Pressure (reduced units)", fontsize=11)
    ax.set_title("Pressure by Phase (mean ± std of mean)", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)

    # Right axis in MPa
    ax_si = ax.twinx()
    ax_si.set_ylim(np.array(ax.get_ylim()) * PRESSURE_MPA)
    ax_si.set_ylabel("Pressure (MPa)", fontsize=11)

    # Annotate bars with values
    for bar, mean, err in zip(bars, means, stderr):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err + 0.02,
                f"{mean:.3f}\n±{err:.3f}",
                ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"figures/pressure{suffix}.png", dpi=150)
    print(f"Saved figures/pressure{suffix}.png")
    plt.show()


def print_summary(data: dict):
    """Print a summary table of pressures in reduced and SI units."""
    print(f"\n{'Phase':<8} {'rho':>5} {'T':>5} {'P (red.)':>12} {'±stderr':>10} {'P (MPa)':>10}")
    print("-" * 55)
    for phase in PHASES:
        pressures = data[phase]["pressures"]
        mean = pressures.mean()
        stderr = pressures.std() / np.sqrt(len(pressures))
        rho = PHASE_PARAMS[phase]["density"]
        temp = PHASE_PARAMS[phase]["temperature"]
        print(f"{phase.capitalize():<8} {rho:>5.1f} {temp:>5.1f} "
              f"{mean:>12.4f} {stderr:>10.4f} {mean * PRESSURE_MPA:>10.2f}")
    print()


def main():
    """Load phase data and produce all plots."""
    parser = argparse.ArgumentParser(description="Plot phase study results")
    parser.add_argument("--bonus", action="store_true",
                        help="Load bonus-point data (*_bonus.npy) and save *_bonus.png")
    args = parser.parse_args()

    suffix = "_bonus" if args.bonus else ""
    data = load_phase_data(suffix)
    print_summary(data)
    plot_pair_correlation(data, suffix)
    plot_pressure(data, suffix)


if __name__ == "__main__":
    main()
