"""
Interactive Matplotlib app for the binary-genome quasispecies model.

Run with:    python interactive_app.py

Controls
--------
* Sliders            : genome length L, mutation rate mu, fitness advantage s
* Radio buttons      : choose fitness landscape
* "Run / Pause"      : animate the quasispecies dynamics
* "Reset"            : restart from a delta on a random genome
* "Equilibrium"      : jump straight to the analytical equilibrium

Panels
------
1. Fitness landscape (bar / line over genome index)
2. Population distribution at the current time
3. Mean fitness vs time, with the equilibrium mean fitness drawn as
   a dashed reference line
4. Equilibrium master-fraction vs mutation rate (the classical error
   threshold curve), recomputed when L / s / landscape changes.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button

import quasispecies as qs


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self, L: int = 8, mu: float = 0.02, s: float = 1.0,
                 landscape: str = "single_peak"):
        self.L = L
        self.mu = mu
        self.s = s
        self.landscape = landscape
        self.t = 0
        self.history_t = [0]
        self.history_phi = []
        self.running = False
        self.rebuild_landscape()
        self.reset_population()

    # ---- rebuilds ---------------------------------------------------------
    def rebuild_landscape(self):
        L = self.L
        self.H = qs.hamming_distance_matrix(L)
        if self.landscape == "single_peak":
            self.f = qs.landscape_single_peak(L, master=0, s=self.s)
        elif self.landscape == "two_peaks":
            # Peak A: tall and sharp at the all-zeros string.
            # Peak B: shorter but flat (radius-1 plateau) at the all-ones string.
            self.f = qs.landscape_two_peaks(L, master_a=0, master_b=(1 << L) - 1,
                                            s_a=self.s, s_b=0.6 * self.s,
                                            plateau_radius=1, H=self.H)
        elif self.landscape == "additive":
            self.f = qs.landscape_additive(L, seed=0)
        elif self.landscape == "random":
            self.f = qs.landscape_random_rugged(L, seed=1, scale=0.4)
        else:
            raise ValueError(self.landscape)
        self.Q = qs.mutation_matrix(L, self.mu, self.H)

    def reset_population(self):
        S = 1 << self.L
        self.x = np.zeros(S)
        # Start as a delta on a *low-fitness* genome so we see the climb.
        start = int(np.argmin(self.f))
        self.x[start] = 1.0
        self.t = 0
        self.history_t = [0]
        self.history_phi = [float(self.f @ self.x)]

    # ---- dynamics ---------------------------------------------------------
    def step(self):
        self.x = qs.quasispecies_step(self.x, self.f, self.Q)
        self.t += 1
        self.history_t.append(self.t)
        self.history_phi.append(float(self.f @ self.x))

    def jump_to_equilibrium(self):
        v, lam = qs.equilibrium_distribution(self.f, self.Q)
        self.x = v
        self.t += 1
        self.history_t.append(self.t)
        self.history_phi.append(lam)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui():
    state = AppState()

    fig = plt.figure(figsize=(13, 8))
    fig.canvas.manager.set_window_title("Quasispecies on binary genomes")
    gs = fig.add_gridspec(
        2, 3,
        left=0.08, right=0.98, bottom=0.32, top=0.95,
        hspace=0.45, wspace=0.30,
    )
    ax_land = fig.add_subplot(gs[0, 0])
    ax_pop  = fig.add_subplot(gs[0, 1])
    ax_phi  = fig.add_subplot(gs[1, 0])
    ax_thr  = fig.add_subplot(gs[1, 1])
    ax_top  = fig.add_subplot(gs[:, 2])

    # ----- sliders / radios / buttons (in a wide bottom strip) ------------
    ax_L     = fig.add_axes([0.08, 0.20, 0.55, 0.025])
    ax_mu    = fig.add_axes([0.08, 0.15, 0.55, 0.025])
    ax_s     = fig.add_axes([0.08, 0.10, 0.55, 0.025])
    ax_radio = fig.add_axes([0.70, 0.06, 0.14, 0.18])
    ax_run   = fig.add_axes([0.86, 0.20, 0.10, 0.05])
    ax_eq    = fig.add_axes([0.86, 0.13, 0.10, 0.05])
    ax_reset = fig.add_axes([0.86, 0.06, 0.10, 0.05])

    sL  = Slider(ax_L,  "L (genome length)", 3, 11,
                 valinit=state.L,  valstep=1)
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

    # ----- error-threshold (right panel) cache ----------------------------
    threshold_cache = {}

    def get_threshold_curve():
        key = (state.L, state.s, state.landscape)
        if key in threshold_cache:
            return threshold_cache[key]
        mu_vals = np.linspace(0.0, 0.5, 41)
        eq_dists, eq_fits = qs.equilibrium_vs_mu(state.L, state.f,
                                                 mu_vals, state.H)
        master = int(np.argmax(state.f))
        master_frac = eq_dists[:, master]
        threshold_cache[key] = (mu_vals, master_frac, eq_fits)
        return threshold_cache[key]

    # ----- top sequence-frequency panel -----------------------------------
    def plot_top_sequences(ax):
        ax.clear()
        top = np.argsort(state.x)[::-1][:10]
        labels = [qs.genome_to_str(int(i), state.L) for i in top]
        ax.barh(range(len(top)), state.x[top], color="#377eb8")
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(labels, fontfamily="monospace", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("frequency")
        ax.set_title("Top-10 sequences in the population", fontsize=10)
        ax.set_xlim(0, max(0.05, state.x[top[0]] * 1.15))

    # ----- redraw helpers --------------------------------------------------
    def draw_landscape():
        ax_land.clear()
        idx = np.arange(state.f.size)
        ax_land.bar(idx, state.f, color="#888", width=1.0)
        master = int(np.argmax(state.f))
        ax_land.bar([master], [state.f[master]], color="#e41a1c", width=1.0,
                    label=f"max @ {qs.genome_to_str(master, state.L)}")
        ax_land.set_xlim(-0.5, state.f.size - 0.5)
        ax_land.set_xlabel("genome index (binary order)")
        ax_land.set_ylabel("fitness f(g)")
        ax_land.set_title(f"Fitness landscape  ({state.landscape}, L={state.L})",
                          fontsize=10)
        ax_land.legend(fontsize=8, loc="upper right")

    def draw_pop():
        ax_pop.clear()
        ax_pop.bar(np.arange(state.x.size), state.x,
                   color="#4daf4a", width=1.0)
        ax_pop.set_xlim(-0.5, state.x.size - 0.5)
        ax_pop.set_xlabel("genome index")
        ax_pop.set_ylabel("frequency x_i")
        ax_pop.set_title(f"Population at t = {state.t}    "
                         f"<f> = {state.history_phi[-1]:.4f}",
                         fontsize=10)
        ax_pop.set_ylim(0, max(0.05, state.x.max() * 1.15))

    def draw_phi():
        ax_phi.clear()
        ax_phi.plot(state.history_t, state.history_phi, "-o",
                    ms=3, color="#377eb8")
        ax_phi.set_xlabel("time step")
        ax_phi.set_ylabel("mean fitness  <f>(t)")
        # equilibrium reference
        _, lam = qs.equilibrium_distribution(state.f, state.Q)
        ax_phi.axhline(lam, ls="--", color="#e41a1c",
                       label=f"equilibrium <f> = {lam:.4f}")
        ax_phi.axhline(state.f.max(), ls=":", color="#999",
                       label=f"max possible <f> = {state.f.max():.4f}")
        ax_phi.set_title("Mean population fitness over time", fontsize=10)
        ax_phi.legend(fontsize=8, loc="lower right")

    def draw_threshold():
        ax_thr.clear()
        mu_vals, master_frac, eq_fits = get_threshold_curve()
        ax_thr.plot(mu_vals, master_frac, "-o", ms=3, color="#984ea3",
                    label="master-sequence fraction")
        # secondary y-axis is overkill in a small subplot; overlay normalised <f>:
        norm_fits = eq_fits / eq_fits.max()
        ax_thr.plot(mu_vals, norm_fits, "-s", ms=3, color="#ff7f00",
                    label="<f> at equilibrium (normalised)")
        ax_thr.axvline(state.mu, ls="--", color="k", alpha=0.5)
        ax_thr.set_xlabel("mutation rate  mu")
        ax_thr.set_ylabel("equilibrium values")
        ax_thr.set_ylim(-0.02, 1.05)
        ax_thr.set_title("Error-threshold curve  (jumps with current mu)",
                         fontsize=10)
        ax_thr.legend(fontsize=8, loc="upper right")

    def redraw_all():
        draw_landscape()
        draw_pop()
        draw_phi()
        draw_threshold()
        plot_top_sequences(ax_top)
        fig.canvas.draw_idle()

    # ----- callbacks -------------------------------------------------------
    def on_L(val):
        state.L = int(val)
        threshold_cache.clear()
        state.rebuild_landscape()
        state.reset_population()
        redraw_all()

    def on_mu(val):
        state.mu = float(val)
        state.Q = qs.mutation_matrix(state.L, state.mu, state.H)
        redraw_all()

    def on_s(val):
        state.s = float(val)
        threshold_cache.clear()
        state.rebuild_landscape()
        state.reset_population()
        redraw_all()

    def on_radio(label):
        state.landscape = label
        threshold_cache.clear()
        state.rebuild_landscape()
        state.reset_population()
        redraw_all()

    def on_run(event):
        state.running = not state.running
        btn_run.label.set_text("Pause" if state.running else "Run")

    def on_eq(event):
        state.jump_to_equilibrium()
        redraw_all()

    def on_reset(event):
        state.reset_population()
        redraw_all()

    sL.on_changed(on_L)
    sMu.on_changed(on_mu)
    sS.on_changed(on_s)
    radio.on_clicked(on_radio)
    btn_run.on_clicked(on_run)
    btn_eq.on_clicked(on_eq)
    btn_reset.on_clicked(on_reset)

    # ----- animation timer ------------------------------------------------
    def tick(event=None):
        if state.running:
            state.step()
            redraw_all()

    timer = fig.canvas.new_timer(interval=120)
    timer.add_callback(tick)
    timer.start()

    redraw_all()

    # keep references alive
    fig._app_widgets = (sL, sMu, sS, radio, btn_run, btn_eq, btn_reset, timer)
    return fig


if __name__ == "__main__":
    build_ui()
    plt.show()
