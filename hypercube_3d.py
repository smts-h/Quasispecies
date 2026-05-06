"""
3D hypercube visualisation of the fitness landscape and population
distribution for the binary-genome quasispecies model.

Each genome g in {0,1}^L is placed at a 3D position obtained by
classical MDS on the Hamming-distance matrix:

    * L = 3  ->  the unit cube (up to rotation)
    * L = 4  ->  a faithful 3D projection of the tesseract
    * L >= 5 ->  the 3D plane that best preserves pairwise Hamming
                 distances (Eckart-Young optimal in the L2 sense)

Edges connect Hamming-distance-1 neighbours, which is exactly the graph
along which one-bit mutations move the population.  Vertex colour
encodes fitness (left panel) or population frequency (right panel);
on the right, vertex size also scales with frequency so the peak of
the quasispecies pops out of the cloud.

Run with:    python hypercube_3d.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import quasispecies as qs


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def embed_hypercube(L: int, H: np.ndarray | None = None) -> np.ndarray:
    """Classical MDS of {0,1}^L into R^3 using the Hamming distance."""
    if H is None:
        H = qs.hamming_distance_matrix(L)
    S = H.shape[0]
    D2 = H.astype(np.float64) ** 2
    J = np.eye(S) - np.ones((S, S)) / S
    B = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(B)
    order = np.argsort(w)[::-1][:3]
    return V[:, order] * np.sqrt(np.clip(w[order], 0.0, None))


def hamming_edges(H: np.ndarray) -> np.ndarray:
    """Index pairs (i, j) with i < j and Hamming(i, j) == 1."""
    iu, ju = np.triu_indices(H.shape[0], k=1)
    mask = H[iu, ju] == 1
    return np.column_stack([iu[mask], ju[mask]])


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State:
    def __init__(self, L: int = 4, mu: float = 0.02, s: float = 1.0,
                 landscape: str = "single_peak"):
        self.L, self.mu, self.s = L, mu, s
        self.landscape = landscape
        self.t = 0
        self.running = False
        self.rebuild_landscape()
        self.reset_population()

    def rebuild_landscape(self):
        L = self.L
        self.H = qs.hamming_distance_matrix(L)
        if self.landscape == "single_peak":
            self.f = qs.landscape_single_peak(L, master=0, s=self.s)
        elif self.landscape == "two_peaks":
            self.f = qs.landscape_two_peaks(L, master_a=0,
                                            master_b=(1 << L) - 1,
                                            s_a=self.s, s_b=0.6 * self.s,
                                            plateau_radius=1, H=self.H)
        elif self.landscape == "additive":
            self.f = qs.landscape_additive(L, seed=0)
        elif self.landscape == "random":
            self.f = qs.landscape_random_rugged(L, seed=1, scale=0.4)
        else:
            raise ValueError(self.landscape)
        self.Q = qs.mutation_matrix(L, self.mu, self.H)
        self.coords = embed_hypercube(L, self.H)
        self.edges = hamming_edges(self.H)

    def reset_population(self):
        S = 1 << self.L
        self.x = np.zeros(S)
        self.x[int(np.argmin(self.f))] = 1.0
        self.t = 0

    def step(self):
        self.x = qs.quasispecies_step(self.x, self.f, self.Q)
        self.t += 1

    def jump_to_equilibrium(self):
        v, _ = qs.equilibrium_distribution(self.f, self.Q)
        self.x = v
        self.t += 1


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui():
    state = State()

    fig = plt.figure(figsize=(13, 7.5))
    fig.canvas.manager.set_window_title("Hypercube view of the quasispecies")
    ax_f = fig.add_subplot(1, 2, 1, projection="3d")
    ax_p = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.30,
                        wspace=0.05)

    # widgets
    ax_L     = fig.add_axes([0.08, 0.20, 0.55, 0.025])
    ax_mu    = fig.add_axes([0.08, 0.15, 0.55, 0.025])
    ax_s     = fig.add_axes([0.08, 0.10, 0.55, 0.025])
    ax_radio = fig.add_axes([0.70, 0.06, 0.14, 0.18])
    ax_run   = fig.add_axes([0.86, 0.20, 0.10, 0.05])
    ax_eq    = fig.add_axes([0.86, 0.13, 0.10, 0.05])
    ax_reset = fig.add_axes([0.86, 0.06, 0.10, 0.05])

    sL  = Slider(ax_L,  "L (genome length)", 3, 8,
                 valinit=state.L, valstep=1)
    sMu = Slider(ax_mu, "mu (per-bit mutation)",
                 0.0, 0.5, valinit=state.mu)
    sS  = Slider(ax_s,  "s (fitness advantage)",
                 0.0, 5.0, valinit=state.s)
    radio = RadioButtons(ax_radio,
                         ("single_peak", "two_peaks", "additive", "random"),
                         active=0)
    btn_run   = Button(ax_run,   "Run")
    btn_eq    = Button(ax_eq,    "Equilibrium")
    btn_reset = Button(ax_reset, "Reset")

    # ------------------------------------------------------------------
    def draw_edges(ax, P, edges):
        if len(edges) == 0:
            return
        segs = P[edges]
        lc = Line3DCollection(segs, colors=(0.35, 0.35, 0.35, 0.25),
                              linewidths=0.6)
        ax.add_collection3d(lc)

    def set_axes(ax, P, title):
        m = np.abs(P).max() * 1.05 if P.size else 1.0
        ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_zlim(-m, m)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_title(title, fontsize=10)

    def label_extremes(ax, P, values, color, n=1):
        """Label the top-n vertices in `values`."""
        order = np.argsort(values)[::-1][:n]
        for k in order:
            ax.text(P[k, 0], P[k, 1], P[k, 2],
                    "  " + qs.genome_to_str(int(k), state.L),
                    color=color, fontsize=8, fontfamily="monospace")

    def redraw():
        # remember the user's camera angle so it survives the redraw
        elev_f, azim_f = ax_f.elev, ax_f.azim
        elev_p, azim_p = ax_p.elev, ax_p.azim
        ax_f.clear(); ax_p.clear()

        P = state.coords
        S = P.shape[0]
        node_size = max(20.0, 900.0 / np.sqrt(S))

        # ---- left: fitness ----------------------------------------------
        draw_edges(ax_f, P, state.edges)
        ax_f.scatter(P[:, 0], P[:, 1], P[:, 2],
                     c=state.f, cmap="viridis",
                     s=node_size, edgecolors="k", linewidths=0.4,
                     depthshade=True)
        master = int(np.argmax(state.f))
        ax_f.scatter(*P[master], facecolor="none", edgecolor="red",
                     s=node_size * 3, linewidths=1.8,
                     label=f"max @ {qs.genome_to_str(master, state.L)}")
        label_extremes(ax_f, P, state.f, color="red", n=1)
        ax_f.legend(fontsize=8, loc="upper left")
        set_axes(ax_f, P,
                 f"Fitness on the L={state.L} hypercube  ({state.landscape})")

        # ---- right: population ------------------------------------------
        draw_edges(ax_p, P, state.edges)
        sizes = node_size * 0.4 + 18.0 * node_size * state.x
        ax_p.scatter(P[:, 0], P[:, 1], P[:, 2],
                     c=state.x, cmap="plasma",
                     s=sizes, edgecolors="k", linewidths=0.3,
                     depthshade=True, vmin=0.0,
                     vmax=max(state.x.max(), 1e-6))
        phi = float(state.f @ state.x)
        label_extremes(ax_p, P, state.x, color="#d6336c", n=1)
        set_axes(ax_p, P,
                 f"Population at t = {state.t}    "
                 f"<f> = {phi:.4f}    H = {qs.population_entropy(state.x):.2f} bits")

        ax_f.view_init(elev=elev_f, azim=azim_f)
        ax_p.view_init(elev=elev_p, azim=azim_p)

        fig.canvas.draw_idle()

    # ----- callbacks ---------------------------------------------------
    def on_L(v):
        state.L = int(v)
        state.rebuild_landscape()
        state.reset_population()
        redraw()

    def on_mu(v):
        state.mu = float(v)
        state.Q = qs.mutation_matrix(state.L, state.mu, state.H)
        redraw()

    def on_s(v):
        state.s = float(v)
        state.rebuild_landscape()
        state.reset_population()
        redraw()

    def on_landscape(label):
        state.landscape = label
        state.rebuild_landscape()
        state.reset_population()
        redraw()

    def on_run(event):
        state.running = not state.running
        btn_run.label.set_text("Pause" if state.running else "Run")

    def on_eq(event):
        state.jump_to_equilibrium()
        redraw()

    def on_reset(event):
        state.reset_population()
        redraw()

    sL.on_changed(on_L)
    sMu.on_changed(on_mu)
    sS.on_changed(on_s)
    radio.on_clicked(on_landscape)
    btn_run.on_clicked(on_run)
    btn_eq.on_clicked(on_eq)
    btn_reset.on_clicked(on_reset)

    def tick(event=None):
        if state.running:
            state.step()
            redraw()

    timer = fig.canvas.new_timer(interval=200)
    timer.add_callback(tick)
    timer.start()

    redraw()
    fig._app_widgets = (sL, sMu, sS, radio,
                        btn_run, btn_eq, btn_reset, timer)
    return fig


if __name__ == "__main__":
    build_ui()
    plt.show()
