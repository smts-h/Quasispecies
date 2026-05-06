"""
Agent-based Wright-Fisher simulation for the binary-genome quasispecies
model: tracks individual lineages and compares the empirical population
distribution with the analytical quasispecies equilibrium.

Why this complements the deterministic app
------------------------------------------
The deterministic quasispecies equation is the *infinite-population*
limit; it tells you where the cloud of genomes settles, but says
nothing about the path a single replicating gene takes through genome
space.

A single lineage is a stochastic Markov chain on the hypercube,
biased by selection (high-fitness parents produce more descendants)
and shaken by mutation.  Each tracked path *does not converge*; it
keeps drifting around the high-fitness region while the *ensemble*
of N agents has its empirical distribution converge to the
quasispecies equilibrium as N -> infinity.

Run with:    python lineage_sim.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import quasispecies as qs
from hypercube_3d import embed_hypercube, hamming_edges


# ---------------------------------------------------------------------------
# Wright-Fisher simulation
# ---------------------------------------------------------------------------
def simulate(L: int, mu: float, f: np.ndarray, N: int, T: int,
             K: int = 5, seed: int = 0, start: int | None = None):
    """
    Discrete-generation Wright-Fisher: select-then-mutate.

    Each generation:
        1. Sample N parents from the current pop with prob. propto fitness.
        2. Each parent produces one child whose bits are flipped i.i.d.
           with probability mu per site.

    Lineage tracking:
        K individuals are tagged at t=0.  Each generation a tagged
        lineage transfers to one randomly chosen child of its tagged
        parent.  If the tagged parent left no offspring that generation
        the lineage "went extinct"; we respawn it on a uniformly-random
        survivor and increment its extinction counter.

    Returns
    -------
    emp         : (T+1, 2^L)  empirical genome frequencies per generation
    paths       : (K, T+1)    integer genome of each tracked lineage
    extinctions : (K,)        number of respawns per lineage
    """
    rng = np.random.default_rng(seed)
    S = 1 << L
    if start is None:
        start = int(np.argmin(f))
    pop = np.full(N, start, dtype=np.int64)

    tracked = rng.choice(N, size=K, replace=False)
    paths = np.zeros((K, T + 1), dtype=np.int64)
    paths[:, 0] = pop[tracked]

    emp = np.zeros((T + 1, S))
    emp[0] = np.bincount(pop, minlength=S) / N

    bit_powers = (1 << np.arange(L)).astype(np.int64)
    extinctions = np.zeros(K, dtype=int)

    for t in range(1, T + 1):
        w = f[pop]
        w = w / w.sum()
        parents = rng.choice(N, size=N, p=w)
        pgen = pop[parents]

        bits = ((pgen[:, None] >> np.arange(L)[None, :]) & 1).astype(np.int8)
        flips = (rng.random((N, L)) < mu).astype(np.int8)
        pop = ((bits ^ flips) * bit_powers).sum(axis=1).astype(np.int64)

        new_tracked = np.empty(K, dtype=np.int64)
        for k in range(K):
            mask = parents == tracked[k]
            if mask.any():
                opts = np.where(mask)[0]
                new_tracked[k] = rng.choice(opts)
            else:
                new_tracked[k] = rng.integers(N)
                extinctions[k] += 1
        tracked = new_tracked
        paths[:, t] = pop[tracked]
        emp[t] = np.bincount(pop, minlength=S) / N

    return emp, paths, extinctions


def build_landscape(L: int, s: float, landscape: str, H: np.ndarray) -> np.ndarray:
    if landscape == "single_peak":
        return qs.landscape_single_peak(L, master=0, s=s)
    if landscape == "two_peaks":
        return qs.landscape_two_peaks(L, master_a=0, master_b=(1 << L) - 1,
                                      s_a=s, s_b=0.6 * s,
                                      plateau_radius=1, H=H)
    if landscape == "additive":
        return qs.landscape_additive(L, seed=0)
    if landscape == "random":
        return qs.landscape_random_rugged(L, seed=1, scale=0.4)
    raise ValueError(landscape)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui():
    state = dict(L=4, mu=0.05, s=2.0, landscape="single_peak",
                 N=500, T=300, K=5, seed=0)
    res: dict = {}

    fig = plt.figure(figsize=(14, 9))
    fig.canvas.manager.set_window_title(
        "Lineage tracking vs. quasispecies equilibrium")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.98,
                          bottom=0.30, top=0.94, hspace=0.40, wspace=0.28)
    ax_dist = fig.add_subplot(gs[0, 0])
    ax_hyp  = fig.add_subplot(gs[0, 1], projection="3d")
    ax_l1   = fig.add_subplot(gs[1, 0])
    ax_ham  = fig.add_subplot(gs[1, 1])

    # widgets
    ax_L     = fig.add_axes([0.07, 0.22, 0.30, 0.022])
    ax_mu    = fig.add_axes([0.07, 0.18, 0.30, 0.022])
    ax_s     = fig.add_axes([0.07, 0.14, 0.30, 0.022])
    ax_N     = fig.add_axes([0.43, 0.22, 0.30, 0.022])
    ax_T     = fig.add_axes([0.43, 0.18, 0.30, 0.022])
    ax_K     = fig.add_axes([0.43, 0.14, 0.30, 0.022])
    ax_seed  = fig.add_axes([0.43, 0.10, 0.30, 0.022])
    ax_radio = fig.add_axes([0.79, 0.10, 0.13, 0.16])
    ax_run   = fig.add_axes([0.07, 0.05, 0.10, 0.05])

    sL    = Slider(ax_L,    "L (genome length)", 3, 8,
                   valinit=state["L"], valstep=1)
    sMu   = Slider(ax_mu,   "mu (per-bit mutation)",
                   0.0, 0.5, valinit=state["mu"])
    sS    = Slider(ax_s,    "s (fitness advantage)",
                   0.0, 5.0, valinit=state["s"])
    sN    = Slider(ax_N,    "N (population)", 50, 3000,
                   valinit=state["N"], valstep=50)
    sT    = Slider(ax_T,    "T (generations)", 50, 1500,
                   valinit=state["T"], valstep=50)
    sK    = Slider(ax_K,    "K (lineages)", 1, 10,
                   valinit=state["K"], valstep=1)
    sSeed = Slider(ax_seed, "RNG seed", 0, 99,
                   valinit=state["seed"], valstep=1)
    radio = RadioButtons(ax_radio,
                         ("single_peak", "two_peaks", "additive", "random"),
                         active=0)
    btn_run = Button(ax_run, "Run")

    # ------------------------------------------------------------------
    def run_simulation():
        L = state["L"]
        H = qs.hamming_distance_matrix(L)
        f = build_landscape(L, state["s"], state["landscape"], H)
        Q = qs.mutation_matrix(L, state["mu"], H)
        v_eq, lam = qs.equilibrium_distribution(f, Q)
        emp, paths, ext = simulate(L, state["mu"], f,
                                   state["N"], state["T"],
                                   K=state["K"], seed=state["seed"])
        coords = embed_hypercube(L, H)
        edges = hamming_edges(H)
        res.clear()
        res.update(dict(L=L, f=f, H=H, Q=Q, v_eq=v_eq, lam=lam,
                        emp=emp, paths=paths, ext=ext,
                        coords=coords, edges=edges))

    # ------------------------------------------------------------------
    def draw_dist():
        ax_dist.clear()
        S = res["v_eq"].size
        x = np.arange(S)
        emp_end = res["emp"][-1]
        width = 0.42
        ax_dist.bar(x - width/2, res["v_eq"], width=width,
                    color="#377eb8", label="theoretical equilibrium")
        ax_dist.bar(x + width/2, emp_end, width=width,
                    color="#e41a1c", alpha=0.85,
                    label=f"empirical (gen {state['T']})")
        ax_dist.set_xlim(-0.5, S - 0.5)
        ax_dist.set_xlabel("genome index")
        ax_dist.set_ylabel("frequency")
        l1_end = float(np.abs(emp_end - res["v_eq"]).sum())
        ax_dist.set_title(f"Equilibrium vs. empirical distribution    "
                          f"(N={state['N']}, |diff|_1={l1_end:.3f})",
                          fontsize=10)
        ax_dist.legend(fontsize=8, loc="upper right")

    def draw_hypercube():
        ax_hyp.clear()
        P = res["coords"]
        edges = res["edges"]
        if len(edges):
            lc = Line3DCollection(P[edges],
                                  colors=(0.55, 0.55, 0.55, 0.30),
                                  linewidths=0.7)
            ax_hyp.add_collection3d(lc)
        # equilibrium mass: grey vertices, size proportional to v_eq
        v = res["v_eq"]
        sz = 30.0 + 1500.0 * v
        ax_hyp.scatter(P[:, 0], P[:, 1], P[:, 2], c=v, cmap="Greys",
                       s=sz, edgecolors="k", linewidths=0.4,
                       depthshade=True, vmin=0.0,
                       vmax=max(v.max(), 1e-6))
        # lineage trajectories
        cmap = plt.colormaps["tab10"]
        K = res["paths"].shape[0]
        for k in range(K):
            xyz = P[res["paths"][k]]
            color = cmap(k % 10)
            ax_hyp.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2],
                        color=color, lw=1.4, alpha=0.85)
            ax_hyp.scatter(*xyz[-1], color=color, s=80,
                           edgecolors="k", linewidths=0.6, zorder=10)
            ax_hyp.scatter(*xyz[0], color=color, s=80, marker="X",
                           edgecolors="k", linewidths=0.6, zorder=10)
        m = np.abs(P).max() * 1.10 if P.size else 1.0
        ax_hyp.set_xlim(-m, m); ax_hyp.set_ylim(-m, m); ax_hyp.set_zlim(-m, m)
        try:
            ax_hyp.set_box_aspect((1, 1, 1))
        except Exception:
            pass
        ax_hyp.set_xticks([]); ax_hyp.set_yticks([]); ax_hyp.set_zticks([])
        ax_hyp.set_title("Lineage paths through the hypercube  "
                         "(grey = equilibrium mass; X = start, O = end)",
                         fontsize=10)

    def draw_l1():
        ax_l1.clear()
        v = res["v_eq"]
        l1 = np.abs(res["emp"] - v).sum(axis=1)
        T = l1.size - 1
        ax_l1.plot(np.arange(T + 1), l1, "-", color="#984ea3", lw=1.5)
        # 1/sqrt(N) finite-population noise floor (rough scale):
        floor = 2.0 / np.sqrt(state["N"])
        ax_l1.axhline(floor, ls="--", color="k", lw=0.8,
                      label=fr"$\sim 2/\sqrt{{N}} = {floor:.3f}$")
        ax_l1.set_xlabel("generation t")
        ax_l1.set_ylabel(r"$\|x_{\mathrm{emp}}(t) - x_{\mathrm{eq}}\|_1$")
        ax_l1.set_title("How fast the cloud locks onto the equilibrium",
                        fontsize=10)
        ax_l1.legend(fontsize=8, loc="upper right")

    def draw_ham():
        ax_ham.clear()
        master = int(np.argmax(res["f"]))
        H = res["H"]
        K, T1 = res["paths"].shape
        cmap = plt.colormaps["tab10"]
        for k in range(K):
            d = H[res["paths"][k], master]
            ext = res["ext"][k]
            ax_ham.plot(np.arange(T1), d, "-",
                        color=cmap(k % 10), lw=1.0, alpha=0.85,
                        label=f"lineage {k} ({ext} ext.)")
        v = res["v_eq"]
        eq_mean = float((v * H[master]).sum())
        ax_ham.axhline(eq_mean, ls="--", color="k", lw=1.0,
                       label=f"eq. mean = {eq_mean:.2f}")
        ax_ham.set_xlabel("generation t")
        ax_ham.set_ylabel(f"Hamming(g_t, master={qs.genome_to_str(master, res['L'])})")
        ax_ham.set_title("Each tracked lineage drifts; the ensemble doesn't",
                         fontsize=10)
        ax_ham.legend(fontsize=7, loc="upper right", ncol=2)

    def redraw_all():
        draw_dist(); draw_hypercube(); draw_l1(); draw_ham()
        fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    def do_run(_event=None):
        run_simulation()
        redraw_all()

    sL.on_changed(lambda v: state.__setitem__("L", int(v)))
    sMu.on_changed(lambda v: state.__setitem__("mu", float(v)))
    sS.on_changed(lambda v: state.__setitem__("s", float(v)))
    sN.on_changed(lambda v: state.__setitem__("N", int(v)))
    sT.on_changed(lambda v: state.__setitem__("T", int(v)))
    sK.on_changed(lambda v: state.__setitem__("K", int(v)))
    sSeed.on_changed(lambda v: state.__setitem__("seed", int(v)))
    radio.on_clicked(lambda lbl: state.__setitem__("landscape", lbl))
    btn_run.on_clicked(do_run)

    do_run()  # initial run
    fig._app_widgets = (sL, sMu, sS, sN, sT, sK, sSeed, radio, btn_run)
    return fig


if __name__ == "__main__":
    build_ui()
    plt.show()
