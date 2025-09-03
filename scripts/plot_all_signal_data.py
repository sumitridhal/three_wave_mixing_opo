#!/usr/bin/env python3
"""
Plot all signal data from output/mps directory

This script plots signal field data from all available files:
- output_roundtrip_*_signal_real.pt
- output_roundtrip_*_signal_imag.pt
"""

import sys
import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, 'src')

from plotting import OPOPlotter

def load_signal_data(output_dir, round_trip):
    """Load signal data for a specific round trip."""
    real_file = os.path.join(output_dir, f"output_roundtrip_{round_trip:04d}_signal_real.pt")
    imag_file = os.path.join(output_dir, f"output_roundtrip_{round_trip:04d}_signal_imag.pt")
    
    if not os.path.exists(real_file) or not os.path.exists(imag_file):
        raise FileNotFoundError(f"Signal data files not found for round trip {round_trip}")
    
    # Load PyTorch tensors and convert to numpy
    real_part = torch.load(real_file).cpu().numpy()
    imag_part = torch.load(imag_file).cpu().numpy()
    
    return real_part, imag_part

def plot_signal_data(real_part, imag_part, round_trip, output_dir):
    """Plot signal data for a specific round trip."""
    # Create complex field
    field = real_part + 1j * imag_part
    
    # Calculate intensity and phase
    intensity = np.abs(field)**2
    phase = np.angle(field)
    
    # Create figure with subplots
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 16))
    
    # Plot real part
    ax1.plot(real_part, 'b-', linewidth=1.5, label=f'Real Part - Round Trip {round_trip}')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'Signal Real Part - Round Trip {round_trip}')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot imaginary part
    ax2.plot(imag_part, 'r-', linewidth=1.5, label=f'Imaginary Part - Round Trip {round_trip}')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Amplitude')
    ax2.set_title(f'Signal Imaginary Part - Round Trip {round_trip}')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot intensity
    ax3.plot(intensity, 'g-', linewidth=1.5, label=f'Intensity - Round Trip {round_trip}')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Normalized Intensity')
    ax3.set_title(f'Signal Intensity - Round Trip {round_trip}')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Plot phase
    ax4.plot(phase, 'm-', linewidth=1.5, label=f'Phase - Round Trip {round_trip}')
    ax4.set_xlabel('Time Step')
    ax4.set_ylabel('Phase (radians)')
    ax4.set_title(f'Signal Phase - Round Trip {round_trip}')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    
    # Save plot
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_filename = os.path.join(plot_dir, f"signal_complete_{round_trip:04d}.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {plot_filename}")
    
    plt.show()
    
    return fig

def main():
    """Plot all available signal data from output/mps directory."""
    print("🎯 Plotting All Signal Data from output/mps")
    print("=" * 50)
    
    output_dir = "output/mps"
    
    # Check if output directory exists
    if not os.path.exists(output_dir):
        print(f"❌ Output directory not found: {output_dir}")
        return
    
    # Find all signal real files
    pattern = os.path.join(output_dir, "output_roundtrip_*_signal_real.pt")
    signal_files = glob.glob(pattern)
    
    if not signal_files:
        print(f"❌ No signal data files found in {output_dir}")
        return
    
    # Extract round trip numbers
    round_trips = []
    for file in signal_files:
        filename = os.path.basename(file)
        parts = filename.split('_')
        if len(parts) >= 3:
            try:
                round_trip = int(parts[2])
                round_trips.append(round_trip)
            except ValueError:
                continue
    
    if not round_trips:
        print("❌ Could not parse round trip numbers from files")
        return
    
    round_trips.sort()
    print(f"📊 Found {len(round_trips)} round trips: {round_trips[:5]}{'...' if len(round_trips) > 5 else ''}")
    
    # Ask user which round trips to plot
    print(f"\n🎨 Plotting Options:")
    print(f"   1. Plot last round trip only (round {round_trips[-1]})")
    print(f"   2. Plot first few round trips (rounds {round_trips[:3]})")
    print(f"   3. Plot last few round trips (rounds {round_trips[-3:]})")
    print(f"   4. Plot all round trips (this may take a while)")
    print(f"   5. Plot specific round trips")
    
    try:
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == "1":
            selected_rounds = [round_trips[-1]]
        elif choice == "2":
            selected_rounds = round_trips[:3]
        elif choice == "3":
            selected_rounds = round_trips[-3:]
        elif choice == "4":
            selected_rounds = round_trips
        elif choice == "5":
            print(f"Available round trips: {round_trips}")
            rounds_input = input("Enter round trip numbers (comma-separated): ").strip()
            try:
                selected_rounds = [int(x.strip()) for x in rounds_input.split(',')]
                # Validate that all selected rounds exist
                selected_rounds = [r for r in selected_rounds if r in round_trips]
                if not selected_rounds:
                    print("❌ No valid round trips selected")
                    return
            except ValueError:
                print("❌ Invalid input format")
                return
        else:
            print("❌ Invalid choice")
            return
        
        print(f"\n🎨 Plotting {len(selected_rounds)} round trips: {selected_rounds}")
        
        # Plot selected round trips
        for i, round_trip in enumerate(selected_rounds):
            try:
                print(f"\n📊 Plotting round trip {round_trip} ({i+1}/{len(selected_rounds)})...")
                
                # Load data
                real_part, imag_part = load_signal_data(output_dir, round_trip)
                
                # Plot data
                fig = plot_signal_data(real_part, imag_part, round_trip, output_dir)
                
                print(f"✅ Successfully plotted round trip {round_trip}")
                
            except Exception as e:
                print(f"❌ Error plotting round trip {round_trip}: {e}")
        
        print(f"\n🎉 Plotting completed!")
        print(f"📁 All plots saved in: {output_dir}/plots/")
        
    except KeyboardInterrupt:
        print(f"\n⚠️  Plotting interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
