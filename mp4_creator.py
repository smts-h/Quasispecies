import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import quasispecies as qs 

def generate_two_peaks_video(filename="two_peaks_dynamics.mp4", frames=30, mu = 0):
    # 1. Simulation Parameters
    L = 8
    s_a = 1.0    # Fitness of Peak A
    s_b = 0.6    # Fitness of Peak B
    
    # 2. Setup Landscape and Matrices
    H = qs.hamming_distance_matrix(L)
    master_a = 0
    master_b = (1 << L) - 1
    
    f = qs.landscape_two_peaks(
        L, master_a=master_a, master_b=master_b,
        s_a=s_a, s_b=s_b, plateau_radius=1, H=H
    )
    
    Q = qs.mutation_matrix(L, mu, H)
    
    # Starting population 100% on Master A
    x = np.zeros(1 << L)
    x[master_a] = 1.0
    
    # 3. Setup Figure
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(bottom=0.15)

    indices = np.arange(x.size)
    
    # --- FIX: Neighborhood Coloring ---
    colors = ['#4daf4a'] * len(indices) # Default green
    
    # Find all indices with Hamming distance <= 1 from master_b
    plateau_b = np.where(H[master_b] <= 1)[0]
    for idx in plateau_b:
        colors[idx] = "#0a86eb" # Blue for Peak B and neighbors
        
    colors[master_a] = '#e41a1c' # Red for Peak A
    
    bar_container = ax.bar(indices, x, color=colors, width=1.0)

    # Formatting
    ax.set_xlim(-0.5, x.size - 0.5)
    ax.set_ylim(0, 1.0) 
    ax.set_title(f"Quasispecies Transition: Sharp Peak (Red) to Flat Plateau (Blue)\nL={L}, mu={mu}")
    ax.set_xlabel("Genome Index")
    ax.set_ylabel("Frequency")

    # 4. Animation Logic
    def update(frame):
        nonlocal x
        if frame > 0:
            x = qs.quasispecies_step(x, f, Q)

        for i, b in enumerate(bar_container):
            b.set_height(x[i])

        max_freq = np.max(x)
        ax.set_ylim(0, max(0.05, max_freq * 1.1))
        
        return bar_container.patches

    # 5. Save
    print(f"Generating two-peak video...")
    # Increased frames to 100 to actually see the transition from A to B
    ani = FuncAnimation(fig, update, frames=frames, blit=True)
    writer = FFMpegWriter(fps=5, bitrate=2000)
    ani.save(filename, writer=writer)
    plt.close()
    print(f"Saved as {filename}")

def generate_comparison_video(filename="population_comparison.mp4", frames=100, mu = 0):
    L = 7
    s_a, s_b = 2.0, 1.4
    
    # 2. Setup Landscape
    H = qs.hamming_distance_matrix(L)
    master_a = 0
    master_b = (1 << L) - 1
    f = qs.landscape_two_peaks(L, master_a=master_a, master_b=master_b,
                               s_a=s_a, s_b=s_b, plateau_radius=1, H=H)
    Q = qs.mutation_matrix(L, mu, H)
    
    # --- Population 1: Delta (Starting at the worst genome) ---
    x1 = np.zeros(1 << L)
    x1[np.argmin(f)] = 1.0
    
    # --- Population 2: Uniform (Spread equally) ---
    x2 = np.ones(1 << L) / (1 << L)
    
    # 3. Setup Figure with 2 Subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    indices = np.arange(1 << L)
    
    # Neighborhood Coloring Logic
    colors = ['#4daf4a'] * len(indices)
    plateau_b = np.where(H[master_b] <= 1)[0]
    for idx in plateau_b: colors[idx] = "#0a86eb"
    colors[master_a] = '#e41a1c'
    
    # Initialize bar containers
    bars1 = ax1.bar(indices, x1, color=colors, width=1.0)
    bars2 = ax2.bar(indices, x2, color=colors, width=1.0)

    # Formatting
    for ax, title in zip([ax1, ax2], ["Delta Start (Worst Genome)", "Uniform Start (All Genomes)"]):
        ax.set_xlim(-0.5, len(indices) - 0.5)
        ax.set_ylim(0, 0.3) # Set a fixed height to see the distributions grow
        ax.set_title(title)
        ax.set_xlabel("Genome Index")
    ax1.set_ylabel("Frequency")
    
    fig.suptitle(f"Comparison of Evolutionary Paths to Equilibrium\n(L={L}, mu={mu})", fontsize=14)

    # 4. Animation Logic
    def update(frame):
        nonlocal x1, x2
        if frame > 0:
            x1 = qs.quasispecies_step(x1, f, Q)
            x2 = qs.quasispecies_step(x2, f, Q)

        # Update heights for both plots
        for i, (b1, b2) in enumerate(zip(bars1, bars2)):
            b1.set_height(x1[i])
            b2.set_height(x2[i])

        return bars1.patches + bars2.patches

    # 5. Save
    print("Generating comparison video...")
    ani = FuncAnimation(fig, update, frames=frames, blit=True)
    writer = FFMpegWriter(fps=10, bitrate=2500)
    ani.save(filename, writer=writer)
    plt.close()
    print(f"Saved as {filename}")

if __name__ == "__main__":
    generate_comparison_video(mu=0.1)
    generate_two_peaks_video(mu=0.1)