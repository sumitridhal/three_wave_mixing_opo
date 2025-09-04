#!/usr/bin/env python3
"""
Simple script to automatically plot the last generated simulation data.
This is equivalent to the MATLAB time_plot.m script that plots the last available data.

Usage:
    python plot_last_generated.py [output_directory] [field_type]
    
Examples:
    python plot_last_generated.py                    # Uses default output/mps and signal
    python plot_last_generated.py output/cuda        # Uses CUDA output directory
    python plot_last_generated.py output/test pump   # Uses test output and pump field
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from plotting import plot_last_round_trip_simple, OPOPlotter

def main():
    """Main function to plot the last generated round trip data."""
    
    # Parse command line arguments
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "output/mps"
    field_type = sys.argv[2] if len(sys.argv) > 2 else "signal"
    
    print(f"🎯 Plotting Last Generated {field_type.capitalize()} Data")
    print(f"📁 Output Directory: {output_dir}")
    print("=" * 50)
    
    try:
        # Check if output directory exists
        if not os.path.exists(output_dir):
            print(f"❌ Output directory not found: {output_dir}")
            print("Available directories:")
            if os.path.exists("output"):
                for item in os.listdir("output"):
                    if os.path.isdir(os.path.join("output", item)):
                        print(f"   - output/{item}")
            return
        
        # Create plotter instance to find the last round trip
        plotter = OPOPlotter(output_dir)
        last_round = plotter.find_last_round_trip(field_type)
        
        print(f"📊 Found last round trip: {last_round}")
        print(f"🎨 Creating plot for {field_type} field...")
        
        # Plot the last round trip data
        plot_last_round_trip_simple(output_dir, field_type)
        
        print(f"\n✅ Successfully plotted {field_type} field from round trip {last_round}")
        print(f"📁 Plot saved in: {output_dir}/plots/")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure you have run a simulation first to generate output files.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
