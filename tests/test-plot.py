#!/usr/bin/env python3
"""
Test script for the new automatic last round trip plotting functionality.
This demonstrates how to automatically plot the last generated simulation data.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from plotting import plot_last_round_trip_simple, OPOPlotter

def main():
    """Test the automatic last round trip plotting."""
    print("🧪 Testing Automatic Last Round Trip Plotting")
    print("=" * 50)
    
    # Test with different output directories
    test_dirs = ["output/test", "output/mps", "output/cuda"]
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            print(f"\n📁 Testing with directory: {test_dir}")
            try:
                # Test the automatic plotting
                plot_last_round_trip_simple(test_dir, "signal")
                print(f"   ✅ Successfully plotted last round trip from {test_dir}")
                
                # Also test the plotter class method
                plotter = OPOPlotter(test_dir)
                last_round = plotter.find_last_round_trip("signal")
                print(f"   📊 Found last round trip: {last_round}")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
        else:
            print(f"   ⚠️  Directory not found: {test_dir}")

if __name__ == "__main__":
    main()