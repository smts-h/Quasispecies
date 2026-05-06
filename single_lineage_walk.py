"""
Real-time animation of a *single* gene walking on the hypercube.

There is no population — just one genome doing a Metropolis-Hastings
random walk on the L-dimensional hypercube:

    1. Propose a new genome by flipping each of the L bits
       independently with probability mu.
    2. Accept the proposal with probability min(1, f(g')/f(g));
       otherwise stay at g.

This is a single-particle Markov chain whose stationary distribution
is pi(g) propto f(g): the gene spends time at each genome in
proportion to its fitness.  Selection is captured purely through the
acceptance rule — no population needed.

The figure shows a large hypercube; every vertex darkens (light grey
-> black) in proportion to log(visit count), and the visit count is
printed next to each visited vertex.  A fading orange trail tracks
the recent path; the start, master, and current vertices are ringed.

Run with:    python single_lineage_walk.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import quasispecies as qs
from hypercube_3d import embed_hypercube, hamming_edges
from lineage_sim import build_landscape


# ---------------------------------------------------------------------------
class State:
    def __init__(self, L: int = 4, mu: float = 0.05, s: float = 2.0,
                 landscape: str = "single_peak", seed: int = 0):
        self.L, self.mu, self.s = L, mu, s
        self.landscape = landscape
        self.seed = seed
        self.running = False
        self.steps_per_frame = 5
        self.rebuild_all()

    def rebuild_all(self):
        L = self.L
        self.H = qs.hamming_distance_matrix(L)
        self.f = build_landscape(L, self.s, self.landscape, self.H)
        self.coords = embed_hypercube(L, self.H)
        self.edges = hamming_edges(self.H)
        self.bit_powers = (1 << np.arange(L)).astype(np.int64)
        self.reset()

    def reset(self):
        S = 1 << self.L
        self.rng = np.random.default_rng(self.seed)
        self.start = int(np.argmin(self.f))
        self.current_gene = self.start
        self.visit_counts = np.zeros(S, dtype=np.int64)
        self.visit_counts[self.start] = 1
        self.path: list[int] = [self.start]
        self.t = 0
        self.accepted = 0

    def step(self):
        """One Metropolis-Hastings step on the fitness landscape."""
        g = self.current_gene
        flips = self.rng.random(self.L) < self.mu
        if flips.any():
            flip_mask = int(flips.astype(np.int64) @ self.bit_powers)
            g_prop = g ^ flip_mask
            ratio = self.f[g_prop] / self.f[g]
            if ratio >= 1.0 or self.rng.random() < ratio:
                g = g_prop
                self.accepted += 1
        self.current_gene = g
        self.visit_counts[g] += 1
        self.path.append(g)
        self.t += 1


# ---------------------------------------------------------------------------
def build_ui():
    state = State()

    fig = plt.figure(figsize=(14.5, 11.5))
    fig.canvas.manager.set_window_title("Single-gene walk on the hypercube")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.22)

    # ---- widgets ----------------------------------------------------------
    ax_L      = fig.add_axes([0.07, 0.180, 0.30, 0.020])
    ax_mu     = fig.add_axes([0.07, 0.150, 0.30, 0.020])
    ax_s      = fig.add_axes([0.07, 0.120, 0.30, 0.020])
    ax_delay  = fig.add_axes([0.07, 0.090, 0.30, 0.020])
    ax_steps  = fig.add_axes([0.07, 0.060, 0.30, 0.020])
    ax_seed   = fig.add_axes([0.07, 0.030, 0.30, 0.020])

    ax_radio  = fig.add_axes([0.43, 0.030, 0.16, 0.150])

    ax_run    = fig.add_axes([0.65, 0.130, 0.10, 0.05])
    ax_step   = fig.add_axes([0.65, 0.070, 0.10, 0.05])
    ax_reset  = fig.add_axes([0.65, 0.010, 0.10, 0.05])

    sL     = Slider(ax_L,     "L (genome length)", 3, 8,
                    valinit=state.L, valstep=1)
    sMu    = Slider(ax_mu,    "mu (per-bit mutation)",
                    0.0, 0.5, valinit=state.mu)
    sS     = Slider(ax_s,     "s (fitness advantage)",
                    0.0, 5.0, valinit=state.s)
    sDelay = Slider(ax_delay, "frame delay (ms)", 5, 600,
                    valinit=80, valstep=5)
    sSteps = Slider(ax_steps, "steps / frame", 1, 200,
                    valinit=state.steps_per_frame, valstep=1)
    sSeed  = Slider(ax_seed,  "seed", 0, 99,
                    valinit=state.seed, valstep=1)
    radio  = RadioButtons(ax_radio,
                          ("single_peak", "two_peaks", "additive", "random"),
                          active=0)
    btn_run   = Button(ax_run,   "Run")
    btn_step  = Button(ax_step,  "Step")
    btn_reset = Button(ax_reset, "Reset")

    # ---- drawing ----------------------------------------------------------
    def redraw():
        elev, azim = ax.elev, ax.azim
        ax.clear()
        P = state.coords
        S = P.shape[0]
        L = state.L

        # cube edges
        if len(state.edges):
            ax.add_collection3d(Line3DCollection(
                P[state.edges],
                colors=(0.40, 0.40, 0.40, 0.45),
                linewidths=1.4))

        # node colours: log-scaled visit counts on the Greys colormap,
        # squashed into [0.12, 1.0] so unvisited nodes are pale grey
        # rather than invisible white.
        counts = state.visit_counts
        max_c = int(max(counts.max(), 1))
        intensity = np.log1p(counts) / np.log1p(max_c)
        node_rgba = plt.cm.Greys(0.12 + 0.88 * intensity)
        node_size = 800 if L <= 4 else (550 if L <= 5 else 320)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2],
                   c=node_rgba, s=node_size,
                   edgecolors="black", linewidths=0.7,
                   depthshade=False, zorder=5)

        # visit counts only (no binary labels)
        font_size = 13 if L <= 4 else (11 if L <= 5 else 9)
        for i in np.where(counts > 0)[0]:
            ax.text(P[i, 0], P[i, 1], P[i, 2],
                    f"  {int(counts[i])}",
                    fontsize=font_size, color="black",
                    fontweight="bold", zorder=15)

        # fading recent trail
        trail_len = 100
        recent = state.path[-trail_len:]
        if len(recent) > 1:
            xyz = P[np.array(recent)]
            segs = np.stack([xyz[:-1], xyz[1:]], axis=1)
            n = len(segs)
            alphas = np.linspace(0.10, 0.95, n)
            seg_colors = np.column_stack([
                np.full(n, 1.00),
                np.full(n, 0.40),
                np.full(n, 0.05),
                alphas,
            ])
            ax.add_collection3d(Line3DCollection(
                segs, colors=seg_colors, linewidths=2.8))

        # markers: start, master, current (binary strings stay only in legend)
        master = int(np.argmax(state.f))
        ax.scatter(*P[state.start], facecolor="none", edgecolor="#2ca02c",
                   s=node_size * 2.5, linewidths=2.2, zorder=18,
                   label=f"start: {qs.genome_to_str(state.start, L)}")
        ax.scatter(*P[master], facecolor="none", edgecolor="gold",
                   s=node_size * 3.0, linewidths=2.6, zorder=19,
                   label=f"master: {qs.genome_to_str(master, L)}")
        g = state.current_gene
        ax.scatter(*P[g], color="red", s=node_size * 2.0,
                   edgecolors="black", linewidths=2.0, zorder=25,
                   label=f"now: {qs.genome_to_str(g, L)}  "
                         f"(f={state.f[g]:.3f})")

        m = np.abs(P).max() * 1.18 if P.size else 1.0
        ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_zlim(-m, m)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

        unique = int((counts > 0).sum())
        ax.set_title(
            f"Single-gene Metropolis walk  -  L={L}, mu={state.mu:.3f}, "
            f"s={state.s:.2f}, {state.landscape}\n"
            f"step t={state.t}    visited {unique}/{S} vertices    "
            f"accepted moves: {state.accepted}",
            fontsize=13)
        ax.legend(fontsize=11, loc="upper left")
        ax.view_init(elev=elev, azim=azim)
        fig.canvas.draw_idle()

    # ---- callbacks --------------------------------------------------------
    def on_L(v):
        state.L = int(v); state.rebuild_all(); redraw()
    def on_mu(v):
        state.mu = float(v); redraw()
    def on_s(v):
        state.s = float(v); state.rebuild_all(); redraw()
    def on_seed(v):
        state.seed = int(v); state.reset(); redraw()
    def on_landscape(label):
        state.landscape = label; state.rebuild_all(); redraw()
    def on_run(event):
        state.running = not state.running
        btn_run.label.set_text("Pause" if state.running else "Run")
    def on_step(event):
        state.step(); redraw()
    def on_reset(event):
        state.reset(); redraw()
    def on_delay(v):
        try:
            timer.interval = int(v)
        except Exception:
            pass
    def on_steps(v):
        state.steps_per_frame = int(v)

    sL.on_changed(on_L)
    sMu.on_changed(on_mu)
    sS.on_changed(on_s)
    sSeed.on_changed(on_seed)
    sDelay.on_changed(on_delay)
    sSteps.on_changed(on_steps)
    radio.on_clicked(on_landscape)
    btn_run.on_clicked(on_run)
    btn_step.on_clicked(on_step)
    btn_reset.on_clicked(on_reset)

    # ---- animation timer --------------------------------------------------
    def tick(event=None):
        if state.running:
            for _ in range(state.steps_per_frame):
                state.step()
            redraw()

    timer = fig.canvas.new_timer(interval=int(sDelay.val))
    timer.add_callback(tick)
    timer.start()

    redraw()
    fig._app_widgets = (sL, sMu, sS, sDelay, sSteps, sSeed, radio,
                        btn_run, btn_step, btn_reset, timer)
    return fig


if __name__ == "__main__":
    build_ui()
    plt.show()
