#!/usr/bin/env python3
"""
Plot data from verify/first using the same logic as time_plot.m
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

def plot_verify_data():
    """Plot data from verify/first using time_plot.m logic."""
    logger = get_logger()
    
    # Parameters from time_plot.m
    c = 3e14  # Speed of light in μm/s
    l = 5000  # Crystal length in μm
    lamdaP = 0.532  # Pump wavelength in μm
    T = 57  # Temperature in °C
    
    # Time parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # Data directory
    data_dir = "verify/first"
    
    logger.info("🎨 Plotting verify/first data using time_plot.m logic")
    logger.info("=" * 60)
    
    # Find available round trips
    available_rounds = []
    for i in range(10000):  # Check up to round 9999
        if (os.path.exists(os.path.join(data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(data_dir, f"output_signal_{i}_i.dat"))):
            available_rounds.append(i)
    
    if not available_rounds:
        logger.error("No signal data found in verify/first")
        return 1
    
    logger.info(f"Found {len(available_rounds)} available round trips")
    logger.info(f"Available rounds: {available_rounds[:10]}{'...' if len(available_rounds) > 10 else ''}")
    
    # Use the last available round trip (like MATLAB uses 9999)
    round_trip = max(available_rounds)
    logger.info(f"Using round trip {round_trip} for plotting")
    
    # Load signal data
    sr = load_cpp_data(data_dir, 'signal', round_trip, 'r')
    si = load_cpp_data(data_dir, 'signal', round_trip, 'i')
    
    if sr is None or si is None:
        logger.error(f"Could not load signal data for round trip {round_trip}")
        return 1
    
    # Create complex signal field (like MATLAB: signal_field = sr + 1i*si)
    signal_field = sr + 1j * si
    
    # Calculate parameters
    a = len(signal_field)  # Length of signal field
    intensity = np.abs(signal_field)**2  # Signal intensity
    phase = np.angle(signal_field)  # Signal phase
    time = np.arange(a) * dt  # Time array
    
    logger.info(f"Signal field length: {a}")
    logger.info(f"Time step: {dt:.2e} s")
    logger.info(f"Total time: {time[-1]:.2e} s")
    logger.info(f"Signal intensity range: {np.min(intensity):.2e} to {np.max(intensity):.2e}")
    
    # Create the plot (matching MATLAB style)
    plt.figure(figsize=(12, 8))
    
    # Plot intensity vs time (converted to ps like MATLAB)
    plt.plot(time / 1e-12, intensity, 'b-', linewidth=1)
    
    # Set labels and formatting (matching MATLAB)
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
    plt.title(f'Signal Intensity vs Time (Round Trip {round_trip})', fontsize=18)
    
    # Add grid and box (like MATLAB)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    
    # Set font size for tick labels
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add some statistics as text
    stats_text = f'Round Trip: {round_trip}\n'
    stats_text += f'Max Intensity: {np.max(intensity):.2e}\n'
    stats_text += f'Mean Intensity: {np.mean(intensity):.2e}\n'
    stats_text += f'Time Range: {time[0]/1e-12:.2f} - {time[-1]/1e-12:.2f} ps'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"verify_signal_intensity_round_{round_trip}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    # Also create a phase plot
    plt.figure(figsize=(12, 8))
    plt.plot(time / 1e-12, phase, 'r-', linewidth=1)
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Signal Phase (rad)', fontsize=16.5)
    plt.title(f'Signal Phase vs Time (Round Trip {round_trip})', fontsize=18)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add phase statistics
    phase_stats = f'Round Trip: {round_trip}\n'
    phase_stats += f'Phase Range: {np.min(phase):.2f} - {np.max(phase):.2f} rad\n'
    phase_stats += f'Phase Std: {np.std(phase):.2f} rad'
    
    plt.text(0.02, 0.98, phase_stats, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the phase plot
    phase_output_file = os.path.join(output_dir, f"verify_signal_phase_round_{round_trip}.png")
    plt.savefig(phase_output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Phase plot saved to: {phase_output_file}")
    
    # Show the phase plot
    plt.show()
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting verify/first data plotting")
    logger.info("Using time_plot.m logic and parameters")
    
    return plot_verify_data()

if __name__ == "__main__":
    sys.exit(main())
