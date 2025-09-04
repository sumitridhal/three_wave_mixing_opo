#!/usr/bin/env python3
"""
Plot Normalized Signal Intensity - MATLAB Equivalent

This script replicates the MATLAB time_plot.m logic:
- sr = signal_real.pt data
- si = signal_imag.pt data
- signal_field = sr + 1i*si
- intensity = abs(signal_field).^2
- Plot intensity vs time
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

def main():
    """Plot normalized signal intensity using MATLAB logic."""
    print("🎯 Plotting Normalized Signal Intensity (MATLAB Equivalent)")
    print("=" * 60)
    
    # MATLAB equivalent parameters
    c = 3e14  # Speed of light in μm/s
    l = 5000  # Crystal length in μm
    lamdaP = 0.532  # Pump wavelength in μm
    T = 57  # Temperature in °C
    
    # Find the last available round trip (equivalent to MATLAB's i = 9999)
    output_dir = "output/mps"
    
    if not os.path.exists(output_dir):
        print(f"❌ Output directory not found: {output_dir}")
        return
    
    # Find the highest round trip number
    import glob
    pattern = os.path.join(output_dir, "output_roundtrip_*_signal_real.pt")
    files = glob.glob(pattern)
    
    if not files:
        print(f"❌ No signal data files found in {output_dir}")
        return
    
    # Extract round trip numbers and find the highest
    round_trips = []
    for file in files:
        filename = os.path.basename(file)
        parts = filename.split('_')
        if len(parts) >= 3:
            try:
                round_trip = int(parts[2])
                round_trips.append(round_trip)
            except ValueError:
                continue
    
    if not round_trips:
        print("❌ Could not parse round trip numbers")
        return
    
    # Use the highest round trip (equivalent to MATLAB's i = 9999)
    i = max(round_trips)
    print(f"📊 Using round trip: {i} (equivalent to MATLAB's i = 9999)")
    
    # Load data files (equivalent to MATLAB's load commands)
    filename1 = os.path.join(output_dir, f"output_roundtrip_{i:04d}_signal_real.pt")
    filename2 = os.path.join(output_dir, f"output_roundtrip_{i:04d}_signal_imag.pt")
    
    if not os.path.exists(filename1) or not os.path.exists(filename2):
        print(f"❌ Data files not found for round trip {i}")
        return
    
    print(f"📁 Loading: {os.path.basename(filename1)}")
    print(f"📁 Loading: {os.path.basename(filename2)}")
    
    # Load data (equivalent to MATLAB's data1 = load(filename1); data2 = load(filename2);)
    data1 = torch.load(filename1).cpu().numpy()  # sr
    data2 = torch.load(filename2).cpu().numpy()  # si
    
    print(f"📊 Data shape: {data1.shape}")
    
    # MATLAB equivalent: sr = [sr; data1]; si = [si; data2];
    sr = data1
    si = data2
    
    # MATLAB equivalent: signal_field = sr + 1i*si;
    signal_field = sr + 1j * si
    
    # MATLAB equivalent calculations
    a = len(signal_field)
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # MATLAB equivalent: intensity = abs(signal_field).^2;
    intensity = np.abs(signal_field)**2
    
    # MATLAB equivalent: time = 0:dt:a*dt-dt;
    time = np.arange(a) * dt
    
    # Convert time to picoseconds for plotting (MATLAB uses time/10^(-12))
    time_ps = time / 1e-12
    
    print(f"📈 Plotting intensity vs time")
    print(f"   Time range: {time_ps[0]:.2f} to {time_ps[-1]:.2f} ps")
    print(f"   Intensity range: {np.min(intensity):.6f} to {np.max(intensity):.6f}")
    
    # Create the plot (equivalent to MATLAB's plot command)
    plt.figure(figsize=(12, 8))
    plt.plot(time_ps, intensity, 'b-', linewidth=1, label='Normalized Signal Intensity')
    
    # MATLAB equivalent labels
    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('Normalized Signal Intensity', fontsize=14)
    plt.title(f'Signal Intensity - Round Trip {i} (MATLAB Equivalent)', fontsize=16)
    
    # MATLAB equivalent: box on; grid on;
    plt.grid(True, alpha=0.3)
    plt.box(True)
    
    plt.legend()
    plt.tight_layout()
    
    # Save the plot
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_filename = os.path.join(plot_dir, f"signal_intensity_matlab_equivalent_{i:04d}.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"💾 Plot saved: {plot_filename}")
    
    plt.show()
    
    print(f"\n✅ Successfully plotted normalized signal intensity!")
    print(f"🎯 This plot is equivalent to the MATLAB time_plot.m script")
    print(f"📊 Round trip: {i}")
    print(f"📈 Data points: {len(intensity)}")
    print(f"⏰ Time span: {time_ps[-1] - time_ps[0]:.2f} ps")

if __name__ == "__main__":
    main()
