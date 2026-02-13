"""Animation utilities for Enactive Inference Model."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from sklearn.decomposition import PCA

from utils.config import STATES
from viz.plotting_utils import STATE_COLORS, STATE_DISPLAY_NAMES


def animate_attractor_dynamics(
    results: dict,
    save_path: str,
    tail_steps: int = 1000,
    interval: int = 50,
    decimate: int = 5,
) -> None:
    """
    Create an animation of the network state trajectory in 2D PCA space.
    
    Args:
        results: Dictionary containing 'network_activations' and 'states'.
        save_path: Path to save the animation (e.g., 'output.gif' or 'output.mp4').
        tail_steps: Number of steps from the end of the simulation to animate.
        interval: Delay between frames in milliseconds.
        decimate: stride for downsampling frames (default: 5)
    """
    # Extract data - network_activations_history is a list of dicts {net_name: float}
    from utils.config import NETWORKS
    
    # helper to convert dict history to numpy array
    def _extract_history_matrix(hist):
        #hist is list of dicts
        mat = []
        for step_data in hist:
            row = [step_data.get(net, 0.0) for net in NETWORKS]
            mat.append(row)
        return np.array(mat)

    history_x = _extract_history_matrix(results["network_activations_history"])
    history_states = results["state_history"]
    
    # Use only the tail for animation to see converged dynamics
    if len(history_x) > tail_steps:
        X = history_x[-tail_steps:]
        S = history_states[-tail_steps:]
    else:
        X = history_x
        S = history_states
        
    # Downsample
    if decimate > 1:
        X = X[::decimate]
        S = S[::decimate]
        
    # Fit PCA on the data to find the 2D plane
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Setup plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(X_pca[:, 0].min() - 0.1, X_pca[:, 0].max() + 0.1)
    ax.set_ylim(X_pca[:, 1].min() - 0.1, X_pca[:, 1].max() + 0.1)
    ax.set_title(f"Network Attractor Dynamics (PCA)\n(Tail {tail_steps} steps, 1/{decimate} subsample)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    
    # Scatters for legend
    for state, color in STATE_COLORS.items():
        ax.scatter([], [], c=color, label=STATE_DISPLAY_NAMES.get(state, state), alpha=0.7)
    ax.legend(loc="upper right")
    
    # Trajectory line and current point
    line, = ax.plot([], [], 'k-', alpha=0.3, linewidth=1)
    point, = ax.plot([], [], 'o', markersize=10, markeredgecolor='k')
    
    # Text for current step and state
    status_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top')

    def init():
        line.set_data([], [])
        point.set_data([], [])
        status_text.set_text('')
        return line, point, status_text

    def update(frame):
        # Show trail up to current frame
        # Trail length in frames (approx 50 real steps / decimate)
        # e.g. 50 steps / 5 = 10 frames
        trail_frames = max(1, 50 // decimate)
        start = max(0, frame - trail_frames)
        
        # Update line
        line.set_data(X_pca[start:frame+1, 0], X_pca[start:frame+1, 1])
        
        # Update point color based on current state
        current_state = S[frame]
        color = STATE_COLORS.get(current_state, "gray")
        point.set_color(color)
        point.set_data([X_pca[frame, 0]], [X_pca[frame, 1]])
        
        # Real step number estimate
        real_step = frame * decimate
        status_text.set_text(f"Step: +{real_step}\nState: {STATE_DISPLAY_NAMES.get(current_state, current_state)}")
        
        return line, point, status_text

    # Create animation
    ani = animation.FuncAnimation(
        fig, 
        update, 
        frames=len(X), 
        init_func=init, 
        blit=False,  # blit=True can cause issues with some backends/writers
        interval=interval
    )
    
    # Save
    if save_path.endswith('.gif'):
        writer = 'pillow'
    else:
        # Check for ffmpeg if not using gif
        if not  animation.writers.is_available('ffmpeg'):
             print("WARNING: ffmpeg not found, falling back to pillow (gif) if possible or skipping.")
             # If user asked for mp4 but no ffmpeg, we might fail or switch to gif
             if save_path.endswith('.mp4'):
                 save_path = save_path.replace('.mp4', '.gif')
                 writer = 'pillow'
                 print(f"Switched to {save_path} using pillow writer.")
             else:
                 writer = 'pillow' # Fallback
        else:
             writer = 'ffmpeg'

    fps = 1000 // interval
    
    print(f"    ... saving animation to {save_path} (frames={len(X)}, fps={fps})")
    try:
        ani.save(save_path, writer=writer, fps=fps)
        print(f"    ... animation saved.")
    except Exception as e:
        print(f"FAILED to save animation: {e}")
        print("Ensure ffmpeg is installed for .mp4, or use .gif")
        
    plt.close(fig)
