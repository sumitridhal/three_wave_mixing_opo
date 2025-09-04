#!/usr/bin/env python3
"""
Example script demonstrating the Python plotting functionality.

This script shows how to use the OPOPlotter class to create plots
equivalent to the MATLAB time_plot.m script.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.plotting import OPOPlotter, plot_time_domain_simple, plot_last_round_trip_simple


def main():
    """Main function demonstrating plotting capabilities."""
    print("🎨 OPO Simulation Plotting Examples")
    print("=" * 50)
    
    # Check if we have output directories
    output_dirs = ["output/mps", "output/cuda"]
    available_dirs = []
    
    for output_dir in output_dirs:
        if os.path.exists(output_dir):
            available_dirs.append(output_dir)
            print(f"✅ Found output directory: {output_dir}")
        else:
            print(f"⚠️  Output directory not found: {output_dir}")
    
    if not available_dirs:
        print("\n❌ No simulation output directories found!")
        print("Please run a simulation first to generate output files.")
        return
    
    # Use the first available output directory
    output_dir = available_dirs[0]
    print(f"\n📊 Using output directory: {output_dir}")
    
    try:
        # Create plotter instance
        plotter = OPOPlotter(output_dir)
        
        # Example 1: Simple time domain plot (equivalent to MATLAB time_plot.m)
        print(f"\n1. Creating time domain plot...")
        try:
            # Try to plot round trip 0 (first round trip)
            plotter.plot_time_domain(0, "signal", save_plot=True, show_plot=False)
            print("   ✅ Time domain plot created successfully")
        except FileNotFoundError:
            print("   ⚠️  No data found for round trip 0, trying other round trips...")
            # Try to find available round trips
            import glob
            pattern = os.path.join(output_dir, "output_roundtrip_*_signal_real.pt")
            files = glob.glob(pattern)
            if files:
                # Extract round trip number from first file
                filename = os.path.basename(files[0])
                round_trip = int(filename.split('_')[2])
                print(f"   📁 Found data for round trip {round_trip}")
                plotter.plot_time_domain(round_trip, "signal", save_plot=True, show_plot=False)
                print("   ✅ Time domain plot created successfully")
            else:
                print("   ❌ No signal data files found")
        
        # Example 2: Field comparison plot
        print(f"\n2. Creating field comparison plot...")
        try:
            # Try to plot comparison of available round trips
            available_rounds = []
            for i in range(10):  # Check first 10 round trips
                try:
                    plotter.load_field_data(i, "signal")
                    available_rounds.append(i)
                    if len(available_rounds) >= 4:  # We need at least 4 for comparison
                        break
                except FileNotFoundError:
                    continue
            
            if len(available_rounds) >= 2:
                plotter.plot_field_comparison(available_rounds, "signal", save_plot=True, show_plot=False)
                print(f"   ✅ Field comparison plot created for rounds: {available_rounds}")
            else:
                print("   ⚠️  Not enough round trips found for comparison")
        except Exception as e:
            print(f"   ❌ Error creating comparison plot: {e}")
        
        # Example 3: Spectrum plot
        print(f"\n3. Creating spectrum plot...")
        try:
            # Use the first available round trip
            if available_rounds:
                round_trip = available_rounds[0]
                plotter.plot_spectrum(round_trip, "signal", save_plot=True, show_plot=False)
                print(f"   ✅ Spectrum plot created for round trip {round_trip}")
            else:
                print("   ⚠️  No round trip data available for spectrum plot")
        except Exception as e:
            print(f"   ❌ Error creating spectrum plot: {e}")
        
        # Example 4: Simple function call (equivalent to MATLAB)
        print(f"\n4. Using simple plotting function...")
        try:
            if available_rounds:
                round_trip = available_rounds[0]
                plot_time_domain_simple(round_trip, output_dir, "signal")
                print(f"   ✅ Simple plot created for round trip {round_trip}")
            else:
                print("   ⚠️  No round trip data available")
        except Exception as e:
            print(f"   ❌ Error using simple plotting function: {e}")
        
        # Example 5: Automatic last round trip plotting (equivalent to MATLAB script)
        print(f"\n5. Automatic last round trip plotting (MATLAB equivalent)...")
        try:
            plot_last_round_trip_simple(output_dir, "signal")
            print("   ✅ Automatic last round trip plot created successfully")
        except Exception as e:
            print(f"   ❌ Error in automatic plotting: {e}")
        
        print(f"\n🎉 Plotting examples completed!")
        print(f"📁 Check the '{output_dir}/plots' directory for generated plots")
        
    except Exception as e:
        print(f"\n❌ Error during plotting: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
