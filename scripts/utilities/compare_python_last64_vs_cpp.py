#!/usr/bin/env python3
"""
Compare Python last 64 rounds with C++ verify/last data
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

def compare_python_last64_vs_cpp():
    """Compare Python last 64 rounds with C++ verify/last data."""
    logger = get_logger()
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    logger.info("🔍 Comparing Python last 64 rounds with C++ verify/last data")
    logger.info("=" * 70)
    
    # Load Python simulation data (last 64 rounds from 10,000 round simulation)
    python_data_file = "output/plots/python_simulation_10000_rounds_combined.png"
    
    # Since we don't have the raw Python data saved, we need to extract it from the simulation
    # Let's load the C++ data first to understand the structure
    cpp_data_dir = "verify/last"
    
    # Find available C++ round trips
    available_cpp_rounds = []
    for i in range(10000):
        if (os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"))):
            available_cpp_rounds.append(i)
    
    if not available_cpp_rounds:
        logger.error("No C++ data found in verify/last")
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
    
    # Now we need to run Python simulation for the last 64 rounds
    # Let's run a quick Python simulation for rounds 9936-9999 to match C++
    logger.info("🔄 Running Python simulation for last 64 rounds (9936-9999)...")
    
    # Import simulation components
    from src.simulator import OPOSimulator
    from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
    from src.lib.logger import set_verbose
    
    set_verbose(False)  # Disable verbose for faster execution
    
    # Setup simulator with C++ parameters
    simulator = OPOSimulator()
    
    # Setup crystal - MATCH C++ PARAMETERS
    crystal = simulator.setup_crystal(
        Lcr=5000.0,  # 5mm crystal length (C++: 5.0e3f)
        T=57.0,      # 57°C temperature (C++: 57.0f)
        Lambda=7.97, # 7.97μm period (C++: 7.97f)
        lp=0.532,    # Pump wavelength (C++: 0.532)
        ls=1.064,    # Signal wavelength (C++: 1.064)
        li=1.064     # Idler wavelength (C++: ls*lp/(ls-lp) ≈ 1.064)
    )
    
    # Setup fields
    fields = simulator.setup_fields(
        power=6.0,   # 6W input power
        waist=31.0,  # 31μm beam waist
        fwhm=1.0     # 1ps FWHM
    )
    
    # Setup cavity
    cavity = simulator.setup_cavity(
        Lcav=20000.0,  # 20mm cavity length
        R=0.98,        # 98% reflectivity
        gdd_factor=1.0,  # 100% GDD compensation
        sat_abs={      # Saturable absorber parameters
            'I_sat': 2.5,
            'mod_depth': 0.10,
            'q_ns': 0.01
        }
    )
    
    # Setup solver
    solver = simulator.setup_solver()
    
    # Run simulation for 10,000 rounds to reach the same state as C++
    logger.info("Running 10,000 rounds to reach steady state...")
    for round_trip in range(10000):
        if round_trip % 1000 == 0:
            logger.info(f"  Round trip {round_trip + 1}/10000")
        
        # Run SSFM through crystal
        solver.ssfm()
        
        # Apply cavity effects
        if solver.cavity:
            # Apply intracavity elements
            if solver.cavity.gdd:
                fields.As = solver.cavity.apply_gdd_compensation(fields.As, fields.w)
                fields.Ai = solver.cavity.apply_gdd_compensation(fields.Ai, fields.w)
            
            if solver.cavity.satabs:
                fields.As = solver.cavity.apply_saturable_absorber(fields.As, solver.cavity.trt)
                fields.Ai = solver.cavity.apply_saturable_absorber(fields.Ai, solver.cavity.trt)
            
            # Apply boundary conditions for resonant fields
            if fields.res_fields[1]:  # Signal resonant
                fields.As = solver.cavity.apply_reflectivity(fields.As)
            if fields.res_fields[2]:  # Idler resonant
                fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
    logger.info("✅ Reached steady state, now collecting last 64 rounds...")
    
    # Now collect the last 64 rounds (equivalent to C++ rounds 9936-9999)
    python_sr = []
    python_si = []
    
    for round_trip in range(64):  # Last 64 rounds
        if round_trip % 10 == 0:
            logger.info(f"  Collecting round {round_trip + 1}/64")
        
        # Run SSFM through crystal
        solver.ssfm()
        
        # Apply cavity effects
        if solver.cavity:
            # Apply intracavity elements
            if solver.cavity.gdd:
                fields.As = solver.cavity.apply_gdd_compensation(fields.As, fields.w)
                fields.Ai = solver.cavity.apply_gdd_compensation(fields.Ai, fields.w)
            
            if solver.cavity.satabs:
                fields.As = solver.cavity.apply_saturable_absorber(fields.As, solver.cavity.trt)
                fields.Ai = solver.cavity.apply_saturable_absorber(fields.Ai, solver.cavity.trt)
            
            # Apply boundary conditions for resonant fields
            if fields.res_fields[1]:  # Signal resonant
                fields.As = solver.cavity.apply_reflectivity(fields.As)
            if fields.res_fields[2]:  # Idler resonant
                fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
        
        # Store signal field data
        signal_real = fields.As.real.detach().cpu().numpy()
        signal_imag = fields.As.imag.detach().cpu().numpy()
        
        # Append like MATLAB: sr = [sr; data1]; si = [si; data2];
        python_sr.extend(signal_real)
        python_si.extend(signal_imag)
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
    # Convert to numpy arrays
    python_sr = np.array(python_sr)
    python_si = np.array(python_si)
    python_signal_field = python_sr + 1j * python_si
    python_intensity = np.abs(python_signal_field)**2
    python_time = np.arange(len(python_signal_field)) * dt
    
    logger.info(f"Python data: {len(python_signal_field)} points, intensity range: {np.min(python_intensity):.2e} to {np.max(python_intensity):.2e}")
    
    # Create comparison plot
    plt.figure(figsize=(15, 10))
    
    # Plot both Python and C++ data
    plt.plot(python_time / 1e-12, python_intensity, 'b-', linewidth=1, label='Python (Last 64 rounds)', alpha=0.8)
    plt.plot(cpp_time / 1e-12, cpp_intensity, 'r-', linewidth=1, label='C++ (verify/last)', alpha=0.8)
    
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
    plt.title('Python vs C++ Signal Intensity Comparison (Last 64 Rounds)', fontsize=18)
    plt.legend(fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add comparison statistics
    comparison_text = f'Python Max: {np.max(python_intensity):.2e}\n'
    comparison_text += f'C++ Max: {np.max(cpp_intensity):.2e}\n'
    comparison_text += f'Python Mean: {np.mean(python_intensity):.2e}\n'
    comparison_text += f'C++ Mean: {np.mean(cpp_intensity):.2e}\n'
    comparison_text += f'Max Ratio: {np.max(python_intensity)/np.max(cpp_intensity):.2f}'
    
    plt.text(0.02, 0.98, comparison_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the comparison plot
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "python_last64_vs_cpp_comparison.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Comparison plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    # Calculate detailed statistics
    logger.info("\n📊 Detailed Comparison Statistics:")
    logger.info("=" * 50)
    logger.info(f"Python (Last 64 rounds):")
    logger.info(f"  Max intensity: {np.max(python_intensity):.2e}")
    logger.info(f"  Min intensity: {np.min(python_intensity):.2e}")
    logger.info(f"  Mean intensity: {np.mean(python_intensity):.2e}")
    logger.info(f"  Std intensity: {np.std(python_intensity):.2e}")
    logger.info(f"  Data points: {len(python_intensity):,}")
    
    logger.info(f"\nC++ (verify/last):")
    logger.info(f"  Max intensity: {np.max(cpp_intensity):.2e}")
    logger.info(f"  Min intensity: {np.min(cpp_intensity):.2e}")
    logger.info(f"  Mean intensity: {np.mean(cpp_intensity):.2e}")
    logger.info(f"  Std intensity: {np.std(cpp_intensity):.2e}")
    logger.info(f"  Data points: {len(cpp_intensity):,}")
    
    # Calculate ratios
    max_ratio = np.max(python_intensity) / np.max(cpp_intensity)
    mean_ratio = np.mean(python_intensity) / np.mean(cpp_intensity)
    
    logger.info(f"\n🔍 Comparison Ratios:")
    logger.info(f"  Max intensity ratio (Python/C++): {max_ratio:.2f}")
    logger.info(f"  Mean intensity ratio (Python/C++): {mean_ratio:.2f}")
    
    if abs(max_ratio - 1.0) < 0.1:
        logger.info("✅ Excellent agreement in maximum intensity!")
    elif abs(max_ratio - 1.0) < 0.5:
        logger.info("✅ Good agreement in maximum intensity!")
    elif abs(max_ratio - 1.0) < 2.0:
        logger.info("⚠️  Moderate agreement in maximum intensity")
    else:
        logger.info("❌ Significant difference in maximum intensity")
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting Python last 64 rounds vs C++ comparison")
    
    return compare_python_last64_vs_cpp()

if __name__ == "__main__":
    sys.exit(main())
