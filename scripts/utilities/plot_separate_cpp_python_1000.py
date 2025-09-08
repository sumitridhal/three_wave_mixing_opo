#!/usr/bin/env python3
"""
Create separate subplots for C++ and Python data in a single image for 1000 rounds comparison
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

def plot_separate_cpp_python_1000():
    """Create separate subplots for C++ and Python data in single image."""
    logger = get_logger()
    
    logger.info("🎨 Creating separate subplots for C++ and Python data")
    logger.info("=" * 60)
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    # Load C++ verify/first data
    cpp_data_dir = "verify/first"
    
    # Find available C++ round trips
    available_cpp_rounds = []
    for i in range(100):
        if (os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"))):
            available_cpp_rounds.append(i)
    
    if not available_cpp_rounds:
        logger.error("No C++ data found in verify/first")
        return 1
    
    logger.info(f"Found {len(available_cpp_rounds)} C++ round trips: {available_cpp_rounds}")
    
    # Load C++ data
    cpp_sr = []
    cpp_si = []
    
    for i in available_cpp_rounds:
        try:
            data_r = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat"), dtype=np.float64)
            data_i = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"), dtype=np.float64)
            cpp_sr.extend(data_r)
            cpp_si.extend(data_i)
        except Exception as e:
            logger.error(f"Error loading C++ round trip {i}: {e}")
            continue
    
    # Convert to numpy arrays
    cpp_sr = np.array(cpp_sr)
    cpp_si = np.array(cpp_si)
    cpp_signal_field = cpp_sr + 1j * cpp_si
    cpp_intensity = np.abs(cpp_signal_field)**2
    cpp_time = np.arange(len(cpp_signal_field)) * dt
    
    logger.info(f"C++ data: {len(cpp_signal_field)} points, intensity range: {np.min(cpp_intensity):.2e} to {np.max(cpp_intensity):.2e}")
    
    # Load Python data (from the 1000-round simulation we just ran)
    # We'll need to run a quick simulation to get the data
    logger.info("Running Python simulation for 1000 rounds...")
    
    from src.simulator import OPOSimulator
    
    # Create simulator with C++ parameters
    simulator = OPOSimulator()
    
    # Setup components with C++ parameters
    simulator.setup_crystal(5000.0, 57.0, 7.97, 0.532, 1.064, 1.064)
    simulator.setup_fields(power=6.0, waist=31.0)
    simulator.setup_solver()
    simulator.setup_cavity(Lcav=20000.0, R=0.98)
    
    # Add GDD compensation and saturable absorber like C++
    simulator.cavity.set_gdd(1.0)
    simulator.cavity.set_sat_abs(I_sat=2.5, mod_depth=0.10, q_ns=0.01)
    
    # Run 1000 rounds
    simulator.solver.run_opo(num_round_trips=1000)
    
    # Get Python signal data
    python_signal = simulator.fields.As.detach().cpu().numpy()
    python_intensity = np.abs(python_signal)**2
    python_time = np.arange(len(python_signal)) * dt
    
    logger.info(f"Python data: {len(python_signal)} points, intensity range: {np.min(python_intensity):.2e} to {np.max(python_intensity):.2e}")
    
    # Create output directory
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # Plot 1: C++ verify/first data
    ax1.plot(cpp_time / 1e-12, cpp_intensity, 'r-', linewidth=1, alpha=0.8)
    ax1.set_xlabel('Time (ps)', fontsize=16.5)
    ax1.set_ylabel('Normalized Signal Intensity', fontsize=16.5)
    ax1.set_title('C++ Signal Intensity vs Time (verify/first - Rounds 0-99)', fontsize=18)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')  # Use log scale to better show the range
    
    # Add statistics for C++
    stats_text_cpp = f'C++ verify/first Data\n'
    stats_text_cpp += f'Rounds: {available_cpp_rounds[0]}-{available_cpp_rounds[-1]}\n'
    stats_text_cpp += f'Total Rounds: {len(available_cpp_rounds)}\n'
    stats_text_cpp += f'Data Points: {len(cpp_intensity):,}\n'
    stats_text_cpp += f'Max Intensity: {np.max(cpp_intensity):.2e}\n'
    stats_text_cpp += f'Min Intensity: {np.min(cpp_intensity):.2e}\n'
    stats_text_cpp += f'Mean Intensity: {np.mean(cpp_intensity):.2e}\n'
    stats_text_cpp += f'Time Range: {cpp_time[0]/1e-12:.2f} - {cpp_time[-1]/1e-12:.2f} ps'
    
    ax1.text(0.02, 0.98, stats_text_cpp, transform=ax1.transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    # Plot 2: Python 1000 rounds data
    ax2.plot(python_time / 1e-12, python_intensity, 'b-', linewidth=1, alpha=0.8)
    ax2.set_xlabel('Time (ps)', fontsize=16.5)
    ax2.set_ylabel('Normalized Signal Intensity', fontsize=16.5)
    ax2.set_title('Python Signal Intensity vs Time (1000 Rounds Simulation)', fontsize=18)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')  # Use log scale to better show the range
    
    # Add statistics for Python
    stats_text_python = f'Python Simulation Data\n'
    stats_text_python += f'Total Rounds: 1000\n'
    stats_text_python += f'Data Points: {len(python_intensity):,}\n'
    stats_text_python += f'Max Intensity: {np.max(python_intensity):.2e}\n'
    stats_text_python += f'Min Intensity: {np.min(python_intensity):.2e}\n'
    stats_text_python += f'Mean Intensity: {np.mean(python_intensity):.2e}\n'
    stats_text_python += f'Time Range: {python_time[0]/1e-12:.2f} - {python_time[-1]/1e-12:.2f} ps'
    
    ax2.text(0.02, 0.98, stats_text_python, transform=ax2.transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(output_dir, "cpp_vs_python_1000_rounds_separate.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"✅ Separate comparison plot saved to: {output_file}")
    
    # Show plot
    plt.show()
    
    # Print summary
    logger.info("\n📊 Summary of Generated Plot:")
    logger.info("=" * 50)
    logger.info(f"Plot file: {output_file}")
    
    logger.info(f"\n🔍 Key Differences:")
    logger.info(f"  C++ max intensity: {np.max(cpp_intensity):.2e}")
    logger.info(f"  Python max intensity: {np.max(python_intensity):.2e}")
    logger.info(f"  C++ is {np.max(cpp_intensity)/np.max(python_intensity):.2f} times higher than Python")
    logger.info(f"  This is a difference of {np.log10(np.max(cpp_intensity)/np.max(python_intensity)):.1f} orders of magnitude")
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Creating separate subplots for C++ and Python data")
    
    return plot_separate_cpp_python_1000()

if __name__ == "__main__":
    sys.exit(main())
