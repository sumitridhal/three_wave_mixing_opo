#!/usr/bin/env python3
"""
Plot ALL signal data from verify/last using time_plot.m logic
Reads all *_r.dat and *_i.dat files and combines them into one plot
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.lib.logger import get_logger

def plot_all_verify_last_data():
    """Plot ALL signal data from verify/last using time_plot.m logic."""
    logger = get_logger()
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # Data directory
    data_dir = "verify/last"
    
    logger.info("🎨 Plotting ALL signal data from verify/last using time_plot.m logic")
    logger.info("=" * 70)
    
    # Initialize arrays like MATLAB: sr = []; si = [];
    sr = []
    si = []
    
    # Find all available round trips
    available_rounds = []
    for i in range(10000):  # Check up to round 9999 like MATLAB
        if (os.path.exists(os.path.join(data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(data_dir, f"output_signal_{i}_i.dat"))):
            available_rounds.append(i)
    
    if not available_rounds:
        logger.error("No signal data found in verify/last")
        return 1
    
    logger.info(f"Found {len(available_rounds)} available round trips")
    logger.info(f"Round trips: {available_rounds}")
    
    # Read ALL data files like MATLAB does
    for i in available_rounds:
        filename_r = f"output_signal_{i}_r.dat"
        filename_i = f"output_signal_{i}_i.dat"
        
        filepath_r = os.path.join(data_dir, filename_r)
        filepath_i = os.path.join(data_dir, filename_i)
        
        try:
            # Load data like MATLAB: data1 = load(filename1); data2 = load(filename2);
            data_r = np.loadtxt(filepath_r, dtype=np.float64)
            data_i = np.loadtxt(filepath_i, dtype=np.float64)
            
            # Append like MATLAB: sr = [sr; data1]; si = [si; data2];
            sr.extend(data_r)
            si.extend(data_i)
            
            if i % 10 == 0:  # Log progress every 10 files
                logger.info(f"  Loaded round trip {i}")
                
        except Exception as e:
            logger.error(f"Error loading round trip {i}: {e}")
            continue
    
    # Convert to numpy arrays
    sr = np.array(sr)
    si = np.array(si)
    
    logger.info(f"Total data points loaded: {len(sr)}")
    logger.info(f"sr shape: {sr.shape}, si shape: {si.shape}")
    
    # Create complex signal field like MATLAB: signal_field = sr + 1i*si;
    signal_field = sr + 1j * si
    
    # Calculate parameters like MATLAB
    a = len(signal_field)  # a = length(signal_field);
    intensity = np.abs(signal_field)**2  # intensity = abs(signal_field).^2;
    time = np.arange(a) * dt  # time = 0:dt:a*dt-dt;
    
    logger.info(f"Signal field length: {a}")
    logger.info(f"Time step: {dt:.2e} s")
    logger.info(f"Total time: {time[-1]:.2e} s")
    logger.info(f"Signal intensity range: {np.min(intensity):.2e} to {np.max(intensity):.2e}")
    
    # Create the plot exactly like MATLAB
    plt.figure(figsize=(12, 8))
    
    # Plot like MATLAB: plot(time/10^(-12),intensity,'LineWidth',1);
    plt.plot(time / 1e-12, intensity, 'b-', linewidth=1)
    
    # Set labels exactly like MATLAB
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
    plt.title('Signal Intensity vs Time (All Round Trips Combined - verify/last)', fontsize=18)
    
    # Add grid and box like MATLAB: box on; grid on;
    plt.grid(True, alpha=0.3)
    plt.box(True)
    
    # Set font size for tick labels
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add statistics
    stats_text = f'Total Round Trips: {len(available_rounds)}\n'
    stats_text += f'Total Data Points: {a:,}\n'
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
    output_file = os.path.join(output_dir, "verify_last_all_signal_data_combined.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Combined plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting ALL verify/last data plotting")
    logger.info("Using exact time_plot.m logic to combine all data files")
    
    return plot_all_verify_last_data()

if __name__ == "__main__":
    sys.exit(main())
