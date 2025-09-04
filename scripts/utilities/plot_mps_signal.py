#!/usr/bin/env python3
"""
Plot signal data from output/mps directory

This script plots the signal field data from the MPS output files:
- output_roundtrip_*_signal_real.pt
- output_roundtrip_*_signal_imag.pt
"""

import sys
import os

# Add src to path
sys.path.insert(0, 'src')

from plotting import plot_last_round_trip_simple, OPOPlotter

def main():
    """Plot signal data from output/mps directory."""
    print("🎯 Plotting Signal Data from output/mps")
    print("=" * 50)
    
    output_dir = "output/mps"
    
    # Check if output directory exists
    if not os.path.exists(output_dir):
        print(f"❌ Output directory not found: {output_dir}")
        return
    
    try:
        # Create plotter instance
        plotter = OPOPlotter(output_dir)
        
        # Find the last available round trip
        last_round = plotter.find_last_round_trip("signal")
        print(f"📊 Found last round trip: {last_round}")
        
        # Plot the signal field (equivalent to MATLAB script)
        print(f"🎨 Plotting signal field from round trip {last_round}...")
        plot_last_round_trip_simple(output_dir, "signal")
        
        print(f"✅ Successfully plotted signal field from round trip {last_round}")
        print(f"📁 Plot saved in: {output_dir}/plots/")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
