import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import quasispecies as qs 

def generate_two_peaks_video(filename="two_peaks_dynamics.mp4", frames=50):
    # 1. Simulation Parameters
    L = 8
    mu = 0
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
    writer = FFMpegWriter(fps=15, bitrate=2000)
    ani.save(filename, writer=writer)
    plt.close()
    print(f"Saved as {filename}")

if __name__ == "__main__":
    generate_two_peaks_video()