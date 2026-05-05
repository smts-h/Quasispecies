"""
Generate every figure that Assignment 3 / Question 1 asks for.

Run with:    python run_analysis.py

Produces (in ./figures/):

  fig1_dynamics.png            mean fitness <f>(t) for several mu
  fig2_equilibrium_dist.png    equilibrium distribution P(d) by Hamming
                               distance to the master, for several mu
  fig3_error_threshold.png     master-fraction & mean fitness vs mu
  fig4_max_vs_equilibrium.png  max possible <f> vs equilibrium <f>(mu)
  fig5_survival_of_flattest.png  two-peak landscape: which peak wins?
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

import quasispecies as qs


OUT = "figures"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1 — mean fitness over time for several mutation rates
# ---------------------------------------------------------------------------
def fig_dynamics(L: int = 10, s: float = 1.0, T: int = 200,
                 mu_list=(0.0, 0.01, 0.05, 0.1, 0.25)):
    H = qs.hamming_distance_matrix(L)
    f = qs.landscape_single_peak(L, master=0, s=s)
    # start as a delta on the worst sequence — i.e. the all-ones string
    x0 = np.zeros(1 << L)
    x0[(1 << L) - 1] = 1.0

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mu in mu_list:
        Q = qs.mutation_matrix(L, mu, H)
        t, phi, _ = qs.simulate(x0, f, Q, T)
        ax.plot(t, phi, label=f"mu = {mu:g}")
    ax.axhline(f.max(), ls=":", color="k",
               label=f"max possible <f> = {f.max():.2f}")
    ax.set_xlabel("time step")
    ax.set_ylabel("mean fitness  <f>(t)")
    ax.set_title(f"Quasispecies dynamics  (single peak, L={L}, s={s})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_dynamics.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — equilibrium distribution by Hamming class
# ---------------------------------------------------------------------------
def fig_equilibrium_distribution(L: int = 10, s: float = 1.0,
                                 mu_list=(0.005, 0.02, 0.05, 0.1, 0.2)):
    H = qs.hamming_distance_matrix(L)
    f = qs.landscape_single_peak(L, master=0, s=s)
    master = 0
    dists = H[master]                      # Hamming distance from master

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.arange(L + 2) - 0.5
    for mu in mu_list:
        Q = qs.mutation_matrix(L, mu, H)
        v, _ = qs.equilibrium_distribution(f, Q)
        # collapse onto Hamming classes
        prob_d = np.array([v[dists == d].sum() for d in range(L + 1)])
        ax.plot(range(L + 1), prob_d, "-o", ms=4, label=f"mu = {mu:g}")
    ax.set_xlabel("Hamming distance to master sequence")
    ax.set_ylabel("equilibrium probability mass")
    ax.set_title(f"Equilibrium quasispecies cloud  (L={L}, s={s})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_equilibrium_dist.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — error threshold:  master-fraction & mean fitness vs mu
# ---------------------------------------------------------------------------
def fig_error_threshold(L: int = 10, s: float = 4.0):
    H = qs.hamming_distance_matrix(L)
    f = qs.landscape_single_peak(L, master=0, s=s)
    mu_vals = np.linspace(0.0, 0.5, 81)
    eq_dists, eq_fits = qs.equilibrium_vs_mu(L, f, mu_vals, H)
    master_frac = eq_dists[:, 0]

    # Eigen's classical estimate for the error threshold (continuous limit)
    mu_c = np.log(1 + s) / L

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(mu_vals, master_frac, "-o", ms=3, color="#984ea3",
             label="master-sequence fraction")
    ax1.set_xlabel("per-bit mutation rate  mu")
    ax1.set_ylabel("master-sequence fraction", color="#984ea3")
    ax1.tick_params(axis="y", labelcolor="#984ea3")
    ax1.axvline(mu_c, ls="--", color="k", alpha=0.6,
                label=f"Eigen estimate mu_c = ln(1+s)/L = {mu_c:.3f}")

    ax2 = ax1.twinx()
    ax2.plot(mu_vals, eq_fits, "-s", ms=3, color="#ff7f00",
             label="equilibrium <f>")
    ax2.axhline(f.max(), ls=":", color="#999", label="max possible <f>")
    ax2.set_ylabel("equilibrium mean fitness", color="#ff7f00")
    ax2.tick_params(axis="y", labelcolor="#ff7f00")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")
    ax1.set_title(f"Error threshold  (L={L}, s={s})")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_error_threshold.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — explicit max vs. equilibrium mean fitness
# ---------------------------------------------------------------------------
def fig_max_vs_equilibrium(L: int = 10, s: float = 2.0):
    H = qs.hamming_distance_matrix(L)
    f = qs.landscape_single_peak(L, master=0, s=s)
    mu_vals = np.linspace(1e-4, 0.3, 60)
    _, eq_fits = qs.equilibrium_vs_mu(L, f, mu_vals, H)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(mu_vals, eq_fits, f.max(),
                    color="#e41a1c", alpha=0.15,
                    label="fitness 'lost' to mutation load")
    ax.plot(mu_vals, eq_fits, "-o", ms=3, color="#377eb8",
            label="equilibrium <f>(mu)")
    ax.axhline(f.max(), ls="--", color="k",
               label=f"max possible <f>  = {f.max():.2f} "
                     "(delta on master)")
    ax.set_xlabel("mutation rate  mu")
    ax.set_ylabel("mean fitness")
    ax.set_title("Quasispecies equilibrium does NOT maximise mean fitness")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_max_vs_equilibrium.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5 — survival of the flattest (two-peak landscape)
# ---------------------------------------------------------------------------
def fig_survival_of_flattest(L: int = 8):
    H = qs.hamming_distance_matrix(L)
    # Peak A: tall sharp peak at all-zeros, fitness 1+sA
    # Peak B: shorter plateau (radius 1) at all-ones,  fitness 1+sB
    sA, sB = 2.0, 1.4
    f = qs.landscape_two_peaks(L, master_a=0, master_b=(1 << L) - 1,
                               s_a=sA, s_b=sB, plateau_radius=1, H=H)
    A = 0
    B = (1 << L) - 1
    near_B = (H[B] <= 1)

    mu_vals = np.linspace(1e-4, 0.25, 60)
    frac_A, frac_B_cloud, mean_fits = [], [], []
    for mu in mu_vals:
        Q = qs.mutation_matrix(L, mu, H)
        v, lam = qs.equilibrium_distribution(f, Q)
        frac_A.append(v[A])
        frac_B_cloud.append(v[near_B].sum())
        mean_fits.append(lam)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # left panel: who wins at equilibrium
    axes[0].plot(mu_vals, frac_A,        "-o", ms=3,
                 label=f"tall-sharp peak A  (1+sA={1+sA})")
    axes[0].plot(mu_vals, frac_B_cloud,  "-s", ms=3,
                 label=f"flat-plateau peak B  (1+sB={1+sB}, radius 1)")
    axes[0].set_xlabel("mutation rate  mu")
    axes[0].set_ylabel("equilibrium probability mass")
    axes[0].set_title("Survival of the flattest")
    axes[0].legend(fontsize=9)

    # right panel: mean fitness with reference to the two peaks
    axes[1].plot(mu_vals, mean_fits, "-o", ms=3, color="#377eb8",
                 label="equilibrium <f>")
    axes[1].axhline(1 + sA, ls=":", color="#e41a1c",
                    label="max possible <f>  (delta on A)")
    axes[1].axhline(1 + sB, ls=":", color="#4daf4a",
                    label="plateau height B")
    axes[1].set_xlabel("mutation rate  mu")
    axes[1].set_ylabel("mean fitness")
    axes[1].set_title("Mean fitness vs mutation rate")
    axes[1].legend(fontsize=9)

    fig.suptitle(f"Two-peak landscape, L={L}: equilibrium can prefer "
                 "the lower but flatter peak", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_survival_of_flattest.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    print("Generating figures into ./figures/ ...")
    fig_dynamics()
    print("  fig1_dynamics.png")
    fig_equilibrium_distribution()
    print("  fig2_equilibrium_dist.png")
    fig_error_threshold()
    print("  fig3_error_threshold.png")
    fig_max_vs_equilibrium()
    print("  fig4_max_vs_equilibrium.png")
    fig_survival_of_flattest()
    print("  fig5_survival_of_flattest.png")
    print("Done.")


if __name__ == "__main__":
    main()
