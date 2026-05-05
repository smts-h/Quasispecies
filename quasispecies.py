"""
Core library for Quasispecies simulation on binary genomes.

Conventions
-----------
* A genome is a binary string of length L, encoded as an integer 0..2^L - 1.
* The state of the population is a probability vector x of length S = 2^L,
  where x[i] is the frequency of genome i.
* Fitness landscape:  f[i] >= 0  is the replication rate of genome i.
* Mutation matrix:    Q[j, i] = Pr(parent j -> child i) per replication.
* Quasispecies equation (discrete-time, Eigen 1971):

        x_i(t+1) = (1 / phi(t)) * sum_j  Q[j, i] * f[j] * x_j(t)

  with phi(t) = sum_j f[j] * x_j(t) = <f>(t)  (the mean fitness).

  In matrix form:   x(t+1) = (W x(t)) / (1^T W x(t)),
  where W = Q^T diag(f).  The equilibrium is the (normalised) Perron
  eigenvector of W; its eigenvalue is the equilibrium mean fitness.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Genome utilities
# ---------------------------------------------------------------------------
def all_genomes(L: int) -> np.ndarray:
    """Return an (2^L, L) array; row i is the bits of integer i."""
    S = 1 << L
    idx = np.arange(S, dtype=np.uint32)[:, None]
    bits = (idx >> np.arange(L)[::-1]) & 1
    return bits.astype(np.int8)


def hamming_distance_matrix(L: int) -> np.ndarray:
    """(2^L, 2^L) integer matrix of Hamming distances between all genomes."""
    G = all_genomes(L)
    # XOR rows pairwise then popcount
    S = G.shape[0]
    out = np.zeros((S, S), dtype=np.int16)
    for i in range(S):
        out[i] = (G ^ G[i]).sum(axis=1)
    return out


def genome_to_str(i: int, L: int) -> str:
    return format(i, f"0{L}b")


# ---------------------------------------------------------------------------
# Mutation matrix
# ---------------------------------------------------------------------------
def mutation_matrix(L: int, mu: float, H: np.ndarray | None = None) -> np.ndarray:
    """
    Per-site, per-replication mutation matrix.

    Each of the L bits flips independently with probability mu, so

        Q[j, i] = mu^d * (1 - mu)^(L - d),   d = Hamming(j, i).

    Rows sum to 1.
    """
    if not 0.0 <= mu <= 1.0:
        raise ValueError("mu must be in [0, 1]")
    if H is None:
        H = hamming_distance_matrix(L)
    if mu == 0.0:
        return np.eye(1 << L)
    Q = (mu ** H) * ((1.0 - mu) ** (L - H))
    return Q


# ---------------------------------------------------------------------------
# Fitness landscapes
# ---------------------------------------------------------------------------
def landscape_single_peak(L: int, master: int = 0, s: float = 1.0,
                          baseline: float = 1.0) -> np.ndarray:
    """
    Sharp single-peak landscape:
        f[master] = baseline * (1 + s),
        f[i]      = baseline                (i != master).
    """
    f = np.full(1 << L, baseline, dtype=np.float64)
    f[master] = baseline * (1.0 + s)
    return f


def landscape_two_peaks(L: int, master_a: int = 0, master_b: int | None = None,
                        s_a: float = 2.0, s_b: float = 1.5,
                        plateau_radius: int = 1, baseline: float = 1.0,
                        H: np.ndarray | None = None) -> np.ndarray:
    """
    Two-peaks landscape that demonstrates 'survival of the flattest'.

    Peak A is *tall and sharp*: only the master sequence has the high fitness.
    Peak B is *shorter but flatter*: every genome within `plateau_radius`
    of `master_b` shares the (lower) plateau fitness.

    At low mutation rate, peak A wins (higher fitness).
    At high mutation rate, peak B wins because most mutational neighbours
    of the plateau still have high fitness, while neighbours of A do not.
    """
    if master_b is None:
        master_b = (1 << L) - 1     # the all-ones string
    if H is None:
        H = hamming_distance_matrix(L)
    f = np.full(1 << L, baseline, dtype=np.float64)
    f[master_a] = baseline * (1.0 + s_a)             # tall sharp peak
    plateau_mask = H[master_b] <= plateau_radius
    f[plateau_mask] = baseline * (1.0 + s_b)         # flat plateau
    f[master_a] = max(f[master_a], baseline * (1.0 + s_a))   # keep A tallest
    return f


def landscape_random_rugged(L: int, seed: int = 0,
                            mean: float = 1.0, scale: float = 0.3) -> np.ndarray:
    """Lognormal random fitnesses — a rugged, multi-peak landscape."""
    rng = np.random.default_rng(seed)
    f = rng.lognormal(mean=np.log(mean), sigma=scale, size=1 << L)
    return f


def landscape_additive(L: int, weights: np.ndarray | None = None,
                       seed: int = 0) -> np.ndarray:
    """Smooth additive landscape: f(g) = 1 + sum_k w_k * g_k.  No epistasis."""
    rng = np.random.default_rng(seed)
    if weights is None:
        weights = rng.uniform(0.0, 1.0, size=L)
    G = all_genomes(L)
    return 1.0 + G @ weights


LANDSCAPES = {
    "single_peak":  landscape_single_peak,
    "two_peaks":    landscape_two_peaks,
    "additive":     landscape_additive,
    "random":       landscape_random_rugged,
}


# ---------------------------------------------------------------------------
# Quasispecies dynamics (deterministic infinite-population limit)
# ---------------------------------------------------------------------------
def quasispecies_step(x: np.ndarray, f: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    One iteration of the discrete-time quasispecies equation.

        y_i = sum_j Q[j, i] * f[j] * x[j]
        x'  = y / sum(y)
    """
    y = Q.T @ (f * x)
    return y / y.sum()


def simulate(x0: np.ndarray, f: np.ndarray, Q: np.ndarray,
             T: int, record_every: int = 1):
    """
    Run T iterations of the quasispecies equation.

    Returns
    -------
    times      : (M,) recording times
    mean_fit   : (M,)  mean fitness over time
    snapshots  : (M, S) population snapshots
    """
    x = x0.copy()
    snaps = [x.copy()]
    fits  = [float(f @ x)]
    times = [0]
    for t in range(1, T + 1):
        x = quasispecies_step(x, f, Q)
        if t % record_every == 0 or t == T:
            snaps.append(x.copy())
            fits.append(float(f @ x))
            times.append(t)
    return np.array(times), np.array(fits), np.array(snaps)


def equilibrium_distribution(f: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Equilibrium of the quasispecies equation = leading right eigenvector of
    W = Q^T diag(f).  The eigenvalue equals the equilibrium mean fitness.
    """
    W = Q.T * f                 # equivalent to Q^T @ diag(f)
    vals, vecs = np.linalg.eig(W)
    k = int(np.argmax(vals.real))
    v = np.real(vecs[:, k])
    if v.sum() < 0:
        v = -v
    v = np.clip(v, 0.0, None)
    v /= v.sum()
    return v, float(vals[k].real)


# ---------------------------------------------------------------------------
# Convenience analysis routines
# ---------------------------------------------------------------------------
def equilibrium_vs_mu(L: int, f: np.ndarray, mu_values: np.ndarray,
                      H: np.ndarray | None = None):
    """For each mu, compute equilibrium distribution and mean fitness."""
    if H is None:
        H = hamming_distance_matrix(L)
    eq_dists = []
    eq_fits  = []
    for mu in mu_values:
        Q = mutation_matrix(L, mu, H)
        v, lam = equilibrium_distribution(f, Q)
        eq_dists.append(v)
        eq_fits.append(lam)
    return np.array(eq_dists), np.array(eq_fits)


def population_entropy(x: np.ndarray) -> float:
    """Shannon entropy (in bits) of the population distribution."""
    p = x[x > 0]
    return float(-(p * np.log2(p)).sum())

