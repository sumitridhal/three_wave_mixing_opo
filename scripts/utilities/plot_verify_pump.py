#!/usr/bin/env python3
"""
Plot pump field data from verify/first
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

def plot_verify_pump():
    """Plot pump field data from verify/first."""
    logger = get_logger()
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # Data directory
    data_dir = "verify/first"
    
    logger.info("🎨 Plotting pump field data from verify/first")
    logger.info("=" * 60)
    
    # Find available round trips
    available_rounds = []
    for i in range(100):
        if (os.path.exists(os.path.join(data_dir, f"output_pump_{i}_r.dat")) and
            os.path.exists(os.path.join(data_dir, f"output_pump_{i}_i.dat"))):
            available_rounds.append(i)
    
    if not available_rounds:
        logger.error("No pump data found in verify/first")
        return 1
    
    logger.info(f"Found {len(available_rounds)} available round trips")
    
    # Use the last available round trip
    round_trip = max(available_rounds)
    logger.info(f"Using round trip {round_trip} for plotting")
    
    # Load pump data
    pr = load_cpp_data(data_dir, 'pump', round_trip, 'r')
    pi = load_cpp_data(data_dir, 'pump', round_trip, 'i')
    
    if pr is None or pi is None:
        logger.error(f"Could not load pump data for round trip {round_trip}")
        return 1
    
    # Create complex pump field
    pump_field = pr + 1j * pi
    
    # Calculate parameters
    a = len(pump_field)
    intensity = np.abs(pump_field)**2
    phase = np.angle(pump_field)
    time = np.arange(a) * dt
    
    logger.info(f"Pump field length: {a}")
    logger.info(f"Pump intensity range: {np.min(intensity):.2e} to {np.max(intensity):.2e}")
    logger.info(f"Pump field is constant: {np.allclose(pump_field, pump_field[0])}")
    
    # Create the plot
    plt.figure(figsize=(15, 10))
    
    # Plot intensity vs time
    plt.subplot(2, 1, 1)
    plt.plot(time / 1e-12, intensity, 'b-', linewidth=2)
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Pump Intensity', fontsize=16.5)
    plt.title(f'Pump Field Intensity vs Time (Round Trip {round_trip})', fontsize=18)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add statistics
    stats_text = f'Round Trip: {round_trip}\n'
    stats_text += f'Max Intensity: {np.max(intensity):.6e}\n'
    stats_text += f'Min Intensity: {np.min(intensity):.6e}\n'
    stats_text += f'Std Intensity: {np.std(intensity):.2e}\n'
    stats_text += f'Constant Field: {np.allclose(pump_field, pump_field[0])}'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Plot phase vs time
    plt.subplot(2, 1, 2)
    plt.plot(time / 1e-12, phase, 'r-', linewidth=2)
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Pump Phase (rad)', fontsize=16.5)
    plt.title(f'Pump Field Phase vs Time (Round Trip {round_trip})', fontsize=18)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add phase statistics
    phase_stats = f'Phase Range: {np.min(phase):.6f} - {np.max(phase):.6f} rad\n'
    phase_stats += f'Phase Std: {np.std(phase):.2e} rad\n'
    phase_stats += f'Constant Phase: {np.allclose(phase, phase[0])}'
    
    plt.text(0.02, 0.98, phase_stats, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"verify_pump_field_round_{round_trip}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Pump plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    # Also create a comparison plot showing pump vs signal
    plt.figure(figsize=(15, 8))
    
    # Load signal data for comparison
    sr = load_cpp_data(data_dir, 'signal', round_trip, 'r')
    si = load_cpp_data(data_dir, 'signal', round_trip, 'i')
    
    if sr is not None and si is not None:
        signal_field = sr + 1j * si
        signal_intensity = np.abs(signal_field)**2
        
        # Plot both on log scale
        plt.semilogy(time / 1e-12, intensity, 'b-', linewidth=2, label='Pump Intensity')
        plt.semilogy(time / 1e-12, signal_intensity, 'r-', linewidth=1, label='Signal Intensity', alpha=0.8)
        
        plt.xlabel('Time (ps)', fontsize=16.5)
        plt.ylabel('Field Intensity (log scale)', fontsize=16.5)
        plt.title(f'Pump vs Signal Intensity Comparison (Round Trip {round_trip})', fontsize=18)
        plt.legend(fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.box(True)
        plt.tick_params(axis='both', which='major', labelsize=14)
        
        # Add comparison statistics
        ratio_text = f'Pump/Signal Ratio: {np.max(intensity)/np.max(signal_intensity):.2e}\n'
        ratio_text += f'Pump Max: {np.max(intensity):.6e}\n'
        ratio_text += f'Signal Max: {np.max(signal_intensity):.6e}'
        
        plt.text(0.02, 0.98, ratio_text, transform=plt.gca().transAxes, 
                 verticalalignment='top', fontsize=12, 
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        plt.tight_layout()
        
        # Save the comparison plot
        comparison_output_file = os.path.join(output_dir, f"verify_pump_signal_comparison_round_{round_trip}.png")
        plt.savefig(comparison_output_file, dpi=300, bbox_inches='tight')
        
        logger.info(f"✅ Comparison plot saved to: {comparison_output_file}")
        
        # Show the comparison plot
        plt.show()
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting verify/first pump field plotting")
    
    return plot_verify_pump()

if __name__ == "__main__":
    sys.exit(main())
