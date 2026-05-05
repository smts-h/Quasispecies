import numpy as np

from quasispecies import (
    all_genomes,
    hamming_distance_matrix,
    genome_to_str,
    mutation_matrix,
    landscape_single_peak,
    landscape_two_peaks,
    landscape_random_rugged,
    landscape_additive,
    quasispecies_step,
    simulate,
    equilibrium_distribution,
    equilibrium_vs_mu,
    population_entropy,
    LANDSCAPES,
)


def print_title(name):
    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)


# -------------------------------------------------------------------------
# Genome utilities
# -------------------------------------------------------------------------

def test_all_genomes():
    print_title("test_all_genomes")

    L = 3
    G = all_genomes(L)

    print("L =", L)
    print("All genomes as bit arrays:")
    print(G)
    print("Shape:", G.shape)


def test_hamming_distance_matrix():
    print_title("test_hamming_distance_matrix")

    L = 3
    H = hamming_distance_matrix(L)

    print("L =", L)
    print("Hamming distance matrix:")
    print(H)
    print("Shape:", H.shape)


def test_genome_to_str():
    print_title("test_genome_to_str")

    L = 4
    i = 5

    result = genome_to_str(i, L)

    print("Genome integer:", i)
    print("Genome length:", L)
    print("Binary string:", result)


# -------------------------------------------------------------------------
# Mutation matrix
# -------------------------------------------------------------------------

def test_mutation_matrix_no_mutation():
    print_title("test_mutation_matrix_no_mutation")

    L = 3
    mu = 0.0

    Q = mutation_matrix(L, mu)

    print("L =", L)
    print("mu =", mu)
    print("Mutation matrix Q:")
    print(Q)
    print("Row sums:", Q.sum(axis=1))


def test_mutation_matrix_with_mutation():
    print_title("test_mutation_matrix_with_mutation")

    L = 2
    mu = 0.1

    Q = mutation_matrix(L, mu)

    print("L =", L)
    print("mu =", mu)
    print("Mutation matrix Q:")
    print(Q)
    print("Row sums:", Q.sum(axis=1))


def test_mutation_matrix_invalid_mu():
    print_title("test_mutation_matrix_invalid_mu")

    L = 3
    mu = 1.5

    try:
        Q = mutation_matrix(L, mu)
        print(Q)
    except ValueError as e:
        print("Caught expected error:")
        print(e)


# -------------------------------------------------------------------------
# Fitness landscapes
# -------------------------------------------------------------------------

def test_landscape_single_peak():
    print_title("test_landscape_single_peak")

    L = 3
    master = 0
    s = 2.0
    baseline = 1.0

    f = landscape_single_peak(L, master=master, s=s, baseline=baseline)

    print("L =", L)
    print("master =", genome_to_str(master, L))
    print("Fitness values:")
    for i, value in enumerate(f):
        print(genome_to_str(i, L), "->", value)


def test_landscape_two_peaks():
    print_title("test_landscape_two_peaks")

    L = 3
    master_a = 0
    master_b = 7
    plateau_radius = 1

    f = landscape_two_peaks(
        L,
        master_a=master_a,
        master_b=master_b,
        s_a=2.0,
        s_b=1.5,
        plateau_radius=plateau_radius,
        baseline=1.0,
    )

    print("L =", L)
    print("Tall sharp peak A:", genome_to_str(master_a, L))
    print("Flatter peak B:", genome_to_str(master_b, L))
    print("Plateau radius:", plateau_radius)
    print("Fitness values:")
    for i, value in enumerate(f):
        print(genome_to_str(i, L), "->", value)


def test_landscape_random_rugged():
    print_title("test_landscape_random_rugged")

    L = 3
    seed = 0

    f = landscape_random_rugged(L, seed=seed, mean=1.0, scale=0.3)

    print("L =", L)
    print("seed =", seed)
    print("Random rugged fitness values:")
    for i, value in enumerate(f):
        print(genome_to_str(i, L), "->", value)


def test_landscape_additive_random_weights():
    print_title("test_landscape_additive_random_weights")

    L = 3
    seed = 0

    f = landscape_additive(L, weights=None, seed=seed)

    print("L =", L)
    print("seed =", seed)
    print("Additive landscape with random weights:")
    for i, value in enumerate(f):
        print(genome_to_str(i, L), "->", value)


def test_landscape_additive_fixed_weights():
    print_title("test_landscape_additive_fixed_weights")

    L = 3
    weights = np.array([0.1, 0.2, 0.3])

    f = landscape_additive(L, weights=weights)

    print("L =", L)
    print("weights =", weights)
    print("Additive landscape with fixed weights:")
    for i, value in enumerate(f):
        print(genome_to_str(i, L), "->", value)


def test_landscapes_dictionary():
    print_title("test_landscapes_dictionary")

    print("Available landscape names:")
    print(list(LANDSCAPES.keys()))

    L = 3
    f = LANDSCAPES["single_peak"](L)

    print("\nExample using LANDSCAPES['single_peak']:")
    print(f)


# -------------------------------------------------------------------------
# Quasispecies dynamics
# -------------------------------------------------------------------------

def test_quasispecies_step():
    print_title("test_quasispecies_step")

    L = 2
    S = 1 << L

    x = np.ones(S) / S
    f = landscape_single_peak(L, master=0, s=2.0, baseline=1.0)
    Q = mutation_matrix(L, mu=0.1)

    x_next = quasispecies_step(x, f, Q)

    print("Initial population x:")
    print(x)

    print("\nFitness f:")
    print(f)

    print("\nMutation matrix Q:")
    print(Q)

    print("\nPopulation after one quasispecies step:")
    print(x_next)

    print("\nSum of new population:")
    print(x_next.sum())


def test_simulate():
    print_title("test_simulate")

    L = 2
    S = 1 << L

    x0 = np.ones(S) / S
    f = landscape_single_peak(L, master=0, s=2.0, baseline=1.0)
    Q = mutation_matrix(L, mu=0.1)

    T = 5
    times, mean_fit, snapshots = simulate(x0, f, Q, T=T, record_every=1)

    print("Times:")
    print(times)

    print("\nMean fitness over time:")
    print(mean_fit)

    print("\nPopulation snapshots:")
    for t, x in zip(times, snapshots):
        print("t =", t, "x =", x, "sum =", x.sum())


def test_equilibrium_distribution():
    print_title("test_equilibrium_distribution")

    L = 2

    f = landscape_single_peak(L, master=0, s=2.0, baseline=1.0)
    Q = mutation_matrix(L, mu=0.1)

    v, lam = equilibrium_distribution(f, Q)

    print("Fitness f:")
    print(f)

    print("\nEquilibrium distribution:")
    for i, value in enumerate(v):
        print(genome_to_str(i, L), "->", value)

    print("\nEquilibrium mean fitness / leading eigenvalue:")
    print(lam)

    print("\nSum of equilibrium distribution:")
    print(v.sum())


# -------------------------------------------------------------------------
# Convenience analysis routines
# -------------------------------------------------------------------------

def test_equilibrium_vs_mu():
    print_title("test_equilibrium_vs_mu")

    L = 2

    f = landscape_single_peak(L, master=0, s=2.0, baseline=1.0)
    mu_values = np.array([0.0, 0.05, 0.1, 0.2, 0.5])

    eq_dists, eq_fits = equilibrium_vs_mu(L, f, mu_values)

    print("Mutation rates:")
    print(mu_values)

    print("\nEquilibrium mean fitness for each mutation rate:")
    print(eq_fits)

    print("\nEquilibrium distributions:")
    for mu, dist, fit in zip(mu_values, eq_dists, eq_fits):
        print("\nmu =", mu)
        print("equilibrium mean fitness =", fit)
        for i, value in enumerate(dist):
            print(genome_to_str(i, L), "->", value)


def test_population_entropy():
    print_title("test_population_entropy")

    x_uniform = np.array([0.25, 0.25, 0.25, 0.25])
    x_concentrated = np.array([1.0, 0.0, 0.0, 0.0])
    x_mixed = np.array([0.7, 0.1, 0.1, 0.1])

    print("Uniform population:")
    print(x_uniform)
    print("Entropy:", population_entropy(x_uniform))

    print("\nConcentrated population:")
    print(x_concentrated)
    print("Entropy:", population_entropy(x_concentrated))

    print("\nMixed population:")
    print(x_mixed)
    print("Entropy:", population_entropy(x_mixed))


# -------------------------------------------------------------------------
# Run all tests
# -------------------------------------------------------------------------

def run_all_tests():
    test_all_genomes()
    test_hamming_distance_matrix()
    test_genome_to_str()

    test_mutation_matrix_no_mutation()
    test_mutation_matrix_with_mutation()
    test_mutation_matrix_invalid_mu()

    test_landscape_single_peak()
    test_landscape_two_peaks()
    test_landscape_random_rugged()
    test_landscape_additive_random_weights()
    test_landscape_additive_fixed_weights()
    test_landscapes_dictionary()

    test_quasispecies_step()
    test_simulate()
    test_equilibrium_distribution()

    test_equilibrium_vs_mu()
    test_population_entropy()


if __name__ == "__main__":
    run_all_tests()