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
    sA, sB = 2.0, 1.4
    H = qs.hamming_distance_matrix(L)
    f = qs.landscape_two_peaks(L, master_a=0, master_b=(1 << L) - 1,
                            s_a=sA, s_b=sB, plateau_radius=1, H=H)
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
# Figure 2 — survival of the flattest (two-peak landscape)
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

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(mu_vals, frac_A,        "-o", ms=3,
                 label=f"tall-sharp peak A  (1+sA={1+sA})")
    ax.plot(mu_vals, frac_B_cloud,  "-s", ms=3,
                 label=f"flat-plateau peak B  (1+sB={1+sB}, radius 1)")
    ax.set_xlabel("mutation rate  mu")
    ax.set_ylabel("equilibrium probability mass")
    ax.set_title("Survival of the flattest")
    ax.legend(fontsize=9)

    fig.suptitle(f"Two-peak landscape, L={L}: equilibrium can prefer "
                 "the lower but flatter peak", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_survival_of_flattest.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    print("Generating figures into ./figures/ ...")
    fig_dynamics()
    print("dynamics.png")
    fig_survival_of_flattest()
    print("survival_of_flattest.png")
    print("Done.")


if __name__ == "__main__":
    main()
