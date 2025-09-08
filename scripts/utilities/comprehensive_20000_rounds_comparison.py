#!/usr/bin/env python3
"""
Comprehensive 20,000 rounds comparison:
1. Side-by-side analysis with C++ verify/first (first 100 rounds)
2. Last 64 rounds comparison with C++ verify/last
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

def load_cpp_verify_first(data_dir):
    """Load C++ data from verify/first directory."""
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"C++ verify/first directory {data_dir} not found!")
    
    # Load signal data
    signal_r_files = sorted(data_dir.glob("*signal*_r.dat"))
    signal_i_files = sorted(data_dir.glob("*signal*_i.dat"))
    
    if not signal_r_files or not signal_i_files:
        raise FileNotFoundError(f"No signal data files found in {data_dir}")
    
    print(f"Found {len(signal_r_files)} C++ verify/first signal files")
    
    # Load first 100 rounds
    cpp_signal_data = []
    for i in range(min(100, len(signal_r_files))):
        try:
            real_data = np.loadtxt(signal_r_files[i])
            imag_data = np.loadtxt(signal_i_files[i])
            complex_data = real_data + 1j * imag_data
            cpp_signal_data.append(complex_data)
        except Exception as e:
            print(f"Warning: Could not load verify/first file {i}: {e}")
            continue
    
    return np.array(cpp_signal_data)

def load_cpp_verify_last(data_dir):
    """Load C++ data from verify/last directory."""
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"C++ verify/last directory {data_dir} not found!")
    
    # Load signal data
    signal_r_files = sorted(data_dir.glob("*signal*_r.dat"))
    signal_i_files = sorted(data_dir.glob("*signal*_i.dat"))
    
    if not signal_r_files or not signal_i_files:
        raise FileNotFoundError(f"No signal data files found in {data_dir}")
    
    print(f"Found {len(signal_r_files)} C++ verify/last signal files")
    
    # Load all available rounds (should be 64)
    cpp_signal_data = []
    for i in range(len(signal_r_files)):
        try:
            real_data = np.loadtxt(signal_r_files[i])
            imag_data = np.loadtxt(signal_i_files[i])
            complex_data = real_data + 1j * imag_data
            cpp_signal_data.append(complex_data)
        except Exception as e:
            print(f"Warning: Could not load verify/last file {i}: {e}")
            continue
    
    return np.array(cpp_signal_data)

def run_python_simulation(rounds=20000):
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

def create_side_by_side_comparison(cpp_verify_first, python_data, output_file):
    """Create side-by-side comparison with C++ verify/first."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # C++ verify/first data - all rounds heatmap
    cpp_intensity = np.abs(cpp_verify_first)**2
    im1 = ax1.imshow(cpp_intensity, aspect='auto', origin='lower', 
                     extent=[0, cpp_verify_first.shape[1], 0, cpp_verify_first.shape[0]],
                     cmap='viridis')
    ax1.set_title('C++ Signal Intensity (verify/first)\nFirst 100 Rounds', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Round Trip')
    
    # Add colorbar for C++
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Intensity', rotation=270, labelpad=20)
    
    # Python data - create a 2D array by repeating the final state
    python_intensity = np.abs(python_data)**2
    python_2d = np.tile(python_intensity, (100, 1))  # Repeat for 100 rows
    
    im2 = ax2.imshow(python_2d, aspect='auto', origin='lower',
                     extent=[0, python_data.shape[0], 0, 100],
                     cmap='viridis')
    ax2.set_title('Python Signal Intensity\nFinal State Repeated (After 20,000 Rounds)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Round Trip (Repeated)')
    
    # Add colorbar for Python
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Intensity', rotation=270, labelpad=20)
    
    # C++ final round only
    cpp_final = cpp_verify_first[-1]
    cpp_final_intensity = np.abs(cpp_final)**2
    ax3.plot(cpp_final_intensity, 'r-', linewidth=1, label='C++ Final Round (100)')
    ax3.set_title('C++ Final Round (Round 100)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Intensity')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Python final state
    ax4.plot(python_intensity, 'b-', linewidth=1, label='Python Final State (20,000)')
    ax4.set_title('Python Final State (After 20,000 Rounds)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Points')
    ax4.set_ylabel('Intensity')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add comparison text
    cpp_max = np.max(cpp_intensity)
    python_max = np.max(python_intensity)
    ratio = python_max / cpp_max if cpp_max > 0 else 0
    
    fig.suptitle(f'C++ verify/first vs Python 20,000 Rounds Comparison\n'
                 f'C++ max: {cpp_max:.2e}, Python max: {python_max:.2e}, Ratio: {ratio:.3f}',
                 fontsize=18, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Side-by-side comparison plot saved to: {output_file}")
    return ratio

def create_last64_comparison(cpp_verify_last, python_data, output_file):
    """Create comparison with C++ verify/last (last 64 rounds)."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # C++ verify/last data - all rounds heatmap
    cpp_intensity = np.abs(cpp_verify_last)**2
    im1 = ax1.imshow(cpp_intensity, aspect='auto', origin='lower', 
                     extent=[0, cpp_verify_last.shape[1], 0, cpp_verify_last.shape[0]],
                     cmap='viridis')
    ax1.set_title('C++ Signal Intensity (verify/last)\nLast 64 Rounds', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Round Trip')
    
    # Add colorbar for C++
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Intensity', rotation=270, labelpad=20)
    
    # Python data - create a 2D array by repeating the final state
    python_intensity = np.abs(python_data)**2
    python_2d = np.tile(python_intensity, (cpp_verify_last.shape[0], 1))  # Repeat for same number of rows
    
    im2 = ax2.imshow(python_2d, aspect='auto', origin='lower',
                     extent=[0, python_data.shape[0], 0, cpp_verify_last.shape[0]],
                     cmap='viridis')
    ax2.set_title('Python Signal Intensity\nFinal State Repeated (After 20,000 Rounds)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Round Trip (Repeated)')
    
    # Add colorbar for Python
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Intensity', rotation=270, labelpad=20)
    
    # C++ final round only
    cpp_final = cpp_verify_last[-1]
    cpp_final_intensity = np.abs(cpp_final)**2
    ax3.plot(cpp_final_intensity, 'r-', linewidth=1, label='C++ Final Round (Last 64)')
    ax3.set_title('C++ Final Round (Last 64 Rounds)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Intensity')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Python final state
    ax4.plot(python_intensity, 'b-', linewidth=1, label='Python Final State (20,000)')
    ax4.set_title('Python Final State (After 20,000 Rounds)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Points')
    ax4.set_ylabel('Intensity')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add comparison text
    cpp_max = np.max(cpp_intensity)
    python_max = np.max(python_intensity)
    ratio = python_max / cpp_max if cpp_max > 0 else 0
    
    fig.suptitle(f'C++ verify/last vs Python 20,000 Rounds Comparison\n'
                 f'C++ max: {cpp_max:.2e}, Python max: {python_max:.2e}, Ratio: {ratio:.3f}',
                 fontsize=18, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Last 64 rounds comparison plot saved to: {output_file}")
    return ratio

def main():
    """Main comparison function."""
    logger = get_logger()
    
    # Paths
    cpp_verify_first_dir = "verify/first"
    cpp_verify_last_dir = "verify/last"
    side_by_side_output = "output/plots/cpp_verify_first_vs_python_20000_rounds.png"
    last64_output = "output/plots/cpp_verify_last_vs_python_20000_rounds.png"
    
    # Create output directory
    os.makedirs(os.path.dirname(side_by_side_output), exist_ok=True)
    
    try:
        # Load C++ verify/first data
        logger.info("Loading C++ verify/first data...")
        cpp_verify_first = load_cpp_verify_first(cpp_verify_first_dir)
        logger.info(f"C++ verify/first data: {cpp_verify_first.shape} rounds, {cpp_verify_first.shape[1]} points per round")
        
        # Load C++ verify/last data
        logger.info("Loading C++ verify/last data...")
        cpp_verify_last = load_cpp_verify_last(cpp_verify_last_dir)
        logger.info(f"C++ verify/last data: {cpp_verify_last.shape} rounds, {cpp_verify_last.shape[1]} points per round")
        
        # Run Python simulation for 20,000 rounds
        logger.info("Running Python simulation for 20,000 rounds...")
        python_simulator = run_python_simulation(rounds=20000)
        
        # Get Python final state
        python_data = python_simulator.fields.As.cpu().numpy()
        logger.info(f"Python final state: {python_data.shape} points")
        
        # 1. Side-by-side analysis with verify/first
        logger.info("Creating side-by-side comparison with verify/first...")
        ratio1 = create_side_by_side_comparison(cpp_verify_first, python_data, side_by_side_output)
        
        # 2. Last 64 rounds comparison with verify/last
        logger.info("Creating last 64 rounds comparison with verify/last...")
        ratio2 = create_last64_comparison(cpp_verify_last, python_data, last64_output)
        
        # Summary
        logger.info(f"\n📊 Comprehensive 20,000 Rounds Comparison Summary:")
        logger.info(f"  Side-by-side plot: {side_by_side_output}")
        logger.info(f"  Last 64 rounds plot: {last64_output}")
        logger.info(f"  C++ verify/first max intensity: {np.max(np.abs(cpp_verify_first)**2):.2e}")
        logger.info(f"  C++ verify/last max intensity: {np.max(np.abs(cpp_verify_last)**2):.2e}")
        logger.info(f"  Python final state max intensity: {np.max(np.abs(python_data)**2):.2e}")
        logger.info(f"  Python/verify/first ratio: {ratio1:.3f}")
        logger.info(f"  Python/verify/last ratio: {ratio2:.3f}")
        logger.info(f"  Difference from verify/first: {abs(np.log10(ratio1)):.1f} orders of magnitude")
        logger.info(f"  Difference from verify/last: {abs(np.log10(ratio2)):.1f} orders of magnitude")
        
        # Assessment
        if ratio1 > 0.5 and ratio1 < 2.0:
            logger.info("  ✅ Good agreement with verify/first!")
        elif ratio1 > 0.1 and ratio1 < 10.0:
            logger.info("  ⚠️  Moderate difference from verify/first - may need further investigation")
        else:
            logger.info("  ❌ Significant difference from verify/first - needs investigation")
            
        if ratio2 > 0.5 and ratio2 < 2.0:
            logger.info("  ✅ Good agreement with verify/last!")
        elif ratio2 > 0.1 and ratio2 < 10.0:
            logger.info("  ⚠️  Moderate difference from verify/last - may need further investigation")
        else:
            logger.info("  ❌ Significant difference from verify/last - needs investigation")
            
    except Exception as e:
        logger.error(f"Error during comparison: {e}")
        raise

if __name__ == "__main__":
    main()
