#!/usr/bin/env python3
"""
Plot signal evolution from verify/first showing multiple round trips
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.lib.logger import get_logger

def load_cpp_data(data_dir, field_type, round_trip, component='r'):
    """Load C++ data from a specific file."""
    filename = f"output_{field_type}_{round_trip}_{component}.dat"
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        return None
    
    try:
        data = np.loadtxt(filepath, dtype=np.float64)
        return data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def plot_verify_evolution():
    """Plot signal evolution from verify/first."""
    logger = get_logger()
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # Data directory
    data_dir = "verify/first"
    
    logger.info("🎨 Plotting signal evolution from verify/first")
    logger.info("=" * 60)
    
    # Find available round trips
    available_rounds = []
    for i in range(100):
        if (os.path.exists(os.path.join(data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(data_dir, f"output_signal_{i}_i.dat"))):
            available_rounds.append(i)
    
    if not available_rounds:
        logger.error("No signal data found in verify/first")
        return 1
    
    logger.info(f"Found {len(available_rounds)} available round trips")
    
    # Select key round trips for plotting
    key_rounds = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 96, 97, 98, 99]
    plot_rounds = [r for r in key_rounds if r in available_rounds]
    
    logger.info(f"Plotting rounds: {plot_rounds}")
    
    # Create the plot
    plt.figure(figsize=(15, 10))
    
    # Color map for different rounds
    colors = plt.cm.viridis(np.linspace(0, 1, len(plot_rounds)))
    
    max_intensities = []
    
    for i, round_trip in enumerate(plot_rounds):
        # Load signal data
        sr = load_cpp_data(data_dir, 'signal', round_trip, 'r')
        si = load_cpp_data(data_dir, 'signal', round_trip, 'i')
        
        if sr is None or si is None:
            continue
        
        # Create complex signal field
        signal_field = sr + 1j * si
        intensity = np.abs(signal_field)**2
        time = np.arange(len(signal_field)) * dt
        
        # Plot intensity vs time
        plt.plot(time / 1e-12, intensity, color=colors[i], linewidth=1, 
                label=f'Round {round_trip}', alpha=0.8)
        
        max_intensities.append(np.max(intensity))
    
    # Set labels and formatting
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
    plt.title('Signal Intensity Evolution (C++ Reference Data)', fontsize=18)
    
    # Add grid and box
    plt.grid(True, alpha=0.3)
    plt.box(True)
    
    # Set font size for tick labels
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    
    # Use log scale for y-axis to better show the small values
    plt.yscale('log')
    
    # Add statistics
    stats_text = f'Total Rounds: {len(plot_rounds)}\n'
    stats_text += f'Max Intensity Range: {np.min(max_intensities):.2e} - {np.max(max_intensities):.2e}\n'
    stats_text += f'Time Range: {time[0]/1e-12:.2f} - {time[-1]/1e-12:.2f} ps'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "verify_signal_evolution.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Evolution plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    # Create a summary plot showing max intensity vs round trip
    plt.figure(figsize=(12, 8))
    
    plt.plot(plot_rounds, max_intensities, 'bo-', linewidth=2, markersize=6)
    plt.xlabel('Round Trip', fontsize=16.5)
    plt.ylabel('Max Signal Intensity', fontsize=16.5)
    plt.title('Maximum Signal Intensity vs Round Trip (C++ Reference)', fontsize=18)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.yscale('log')
    
    # Add trend line
    if len(plot_rounds) > 1:
        z = np.polyfit(plot_rounds, np.log10(max_intensities), 1)
        p = np.poly1d(z)
        plt.plot(plot_rounds, 10**p(plot_rounds), 'r--', alpha=0.7, 
                label=f'Trend (slope: {z[0]:.3f})')
        plt.legend()
    
    plt.tight_layout()
    
    # Save the summary plot
    summary_output_file = os.path.join(output_dir, "verify_signal_max_intensity.png")
    plt.savefig(summary_output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Summary plot saved to: {summary_output_file}")
    
    # Show the summary plot
    plt.show()
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting verify/first signal evolution plotting")
    
    return plot_verify_evolution()

if __name__ == "__main__":
    sys.exit(main())
