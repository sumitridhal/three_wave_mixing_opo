#!/usr/bin/env python3
"""
Compare first 100 rounds of Python simulation with C++ verify/first data.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from src.simulator import OPOSimulator
from src.lib.logger import get_logger

def load_cpp_data(data_dir):
    """Load C++ data from verify/first directory."""
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"C++ data directory {data_dir} not found!")
    
    # Load signal data
    signal_r_files = sorted(data_dir.glob("*signal*_r.dat"))
    signal_i_files = sorted(data_dir.glob("*signal*_i.dat"))
    
    if not signal_r_files or not signal_i_files:
        raise FileNotFoundError(f"No signal data files found in {data_dir}")
    
    print(f"Found {len(signal_r_files)} C++ signal files")
    
    # Load first 100 rounds
    cpp_signal_data = []
    for i in range(min(100, len(signal_r_files))):
        try:
            real_data = np.loadtxt(signal_r_files[i])
            imag_data = np.loadtxt(signal_i_files[i])
            complex_data = real_data + 1j * imag_data
            cpp_signal_data.append(complex_data)
        except Exception as e:
            print(f"Warning: Could not load file {i}: {e}")
            continue
    
    return np.array(cpp_signal_data)

def run_python_simulation(rounds=100):
    """Run Python simulation for specified number of rounds."""
    print(f"Running Python simulation for {rounds} rounds...")
    
    # Setup simulator
    simulator = OPOSimulator()
    
    # Setup crystal (MgOsPPLT with C++ parameters)
    simulator.setup_crystal(
        Lcr=5000.0,  # 5mm in μm
        T=57.0,      # 57°C
        Lambda=7.97, # 7.97 μm
        lp=0.532,    # 532 nm
        ls=1.064,    # 1064 nm  
        li=1.064     # 1064 nm (idler = signal for OPO)
    )
    
    # Setup fields
    simulator.setup_fields(
        power=6.0,   # 6W
        waist=31.0   # 31 μm
    )
    
    # Setup cavity
    simulator.setup_cavity(
        Lcav=20000.0,  # 20mm in μm
        R=0.98         # 98% reflectivity
    )
    
    # Setup solver
    simulator.setup_solver()
    
    # Add cavity elements to match C++
    simulator.cavity.set_gdd(1.0)  # GDD compensation
    simulator.cavity.set_sat_abs(
        I_sat=2.5,      # Saturation intensity
        mod_depth=0.10, # Modulation depth
        q_ns=0.01       # Non-saturable loss
    )
    
    # Run simulation directly through solver
    simulator.solver.run_opo(num_round_trips=rounds, save_round_trips=list(range(rounds)))
    
    return simulator

def compare_data(cpp_data, python_simulator):
    """Compare C++ and Python data."""
    print(f"C++ data shape: {cpp_data.shape}")
    print(f"Python data shape: {python_simulator.fields.As.shape}")
    
    # Get Python signal data - this is the final state after 100 rounds
    python_signal_final = python_simulator.fields.As.cpu().numpy()
    
    # For comparison, we'll compare the final Python state with the final C++ state
    # C++ data has 100 rounds, Python has the final state after 100 rounds
    cpp_final = cpp_data[-1]  # Last round from C++
    
    print(f"Comparing final states:")
    print(f"  C++ final round shape: {cpp_final.shape}")
    print(f"  Python final state shape: {python_signal_final.shape}")
    
    # Calculate statistics for final states
    cpp_max = np.max(np.abs(cpp_final))
    python_max = np.max(np.abs(python_signal_final))
    
    cpp_mean = np.mean(np.abs(cpp_final))
    python_mean = np.mean(np.abs(python_signal_final))
    
    print(f"\n📊 Final State Comparison Statistics:")
    print(f"  C++ final max intensity: {cpp_max:.2e}")
    print(f"  Python final max intensity: {python_max:.2e}")
    print(f"  C++ final mean intensity: {cpp_mean:.2e}")
    print(f"  Python final mean intensity: {python_mean:.2e}")
    
    if cpp_max > 0:
        ratio = python_max / cpp_max
        print(f"  Python/C++ ratio: {ratio:.3f}")
        print(f"  Difference: {abs(1-ratio)*100:.1f}%")
    
    return cpp_data, python_signal_final

def create_comparison_plot(cpp_data, python_data, output_file):
    """Create comparison plot with separate subplots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # C++ data plot - show all 100 rounds
    cpp_intensity = np.abs(cpp_data)**2
    im1 = ax1.imshow(cpp_intensity, aspect='auto', origin='lower', 
                     extent=[0, cpp_data.shape[1], 0, cpp_data.shape[0]],
                     cmap='viridis')
    ax1.set_title('C++ Signal Intensity (verify/first)\nAll 100 Rounds', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Round Trip')
    
    # Add colorbar for C++
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Intensity', rotation=270, labelpad=20)
    
    # Python data plot - show final state as 1D plot
    python_intensity = np.abs(python_data)**2
    ax2.plot(python_intensity, 'b-', linewidth=1)
    ax2.set_title('Python Signal Intensity\nFinal State (After 100 Rounds)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Intensity')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Add comparison text
    cpp_max = np.max(cpp_intensity)
    python_max = np.max(python_intensity)
    ratio = python_max / cpp_max if cpp_max > 0 else 0
    
    fig.suptitle(f'C++ vs Python Signal Comparison (First 100 Rounds)\n'
                 f'C++ max: {cpp_max:.2e}, Python max: {python_max:.2e}, Ratio: {ratio:.3f}',
                 fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Comparison plot saved to: {output_file}")
    return ratio

def main():
    """Main comparison function."""
    logger = get_logger()
    
    # Paths
    cpp_data_dir = "verify/first"
    output_file = "output/plots/cpp_vs_python_first_100_rounds.png"
    
    # Create output directory
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    try:
        # Load C++ data
        logger.info("Loading C++ data from verify/first...")
        cpp_data = load_cpp_data(cpp_data_dir)
        logger.info(f"C++ data: {cpp_data.shape} rounds, {cpp_data.shape[1]} points per round")
        
        # Run Python simulation
        logger.info("Running Python simulation...")
        python_simulator = run_python_simulation(rounds=100)
        
        # Compare data
        logger.info("Comparing data...")
        cpp_data, python_data = compare_data(cpp_data, python_simulator)
        
        # Create comparison plot
        logger.info("Creating comparison plot...")
        ratio = create_comparison_plot(cpp_data, python_data, output_file)
        
        # Summary
        logger.info(f"\n📊 Summary of First 100 Rounds Comparison:")
        logger.info(f"  Plot file: {output_file}")
        logger.info(f"  C++ final round max intensity: {np.max(np.abs(cpp_data[-1])**2):.2e}")
        logger.info(f"  Python final state max intensity: {np.max(np.abs(python_data)**2):.2e}")
        logger.info(f"  Python/C++ ratio: {ratio:.3f}")
        logger.info(f"  This is a difference of {abs(np.log10(ratio)):.1f} orders of magnitude")
        
        if ratio > 0.5 and ratio < 2.0:
            logger.info("  ✅ Good agreement between C++ and Python!")
        elif ratio > 0.1 and ratio < 10.0:
            logger.info("  ⚠️  Moderate difference - may need further investigation")
        else:
            logger.info("  ❌ Significant difference - needs investigation")
            
    except Exception as e:
        logger.error(f"Error during comparison: {e}")
        raise

if __name__ == "__main__":
    main()
