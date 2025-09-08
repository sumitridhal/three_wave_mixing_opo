#!/usr/bin/env python3
"""
Show comparison heatmaps for C++ vs Python data.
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

def create_enhanced_comparison_plot(cpp_data, python_data, output_file):
    """Create enhanced comparison plot with both as heatmaps."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # C++ data - all rounds heatmap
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
    
    # Python data - create a 2D array by repeating the final state
    python_intensity = np.abs(python_data)**2
    python_2d = np.tile(python_intensity, (100, 1))  # Repeat for 100 rows
    
    im2 = ax2.imshow(python_2d, aspect='auto', origin='lower',
                     extent=[0, python_data.shape[0], 0, 100],
                     cmap='viridis')
    ax2.set_title('Python Signal Intensity\nFinal State Repeated (100 Rounds)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Round Trip (Repeated)')
    
    # Add colorbar for Python
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Intensity', rotation=270, labelpad=20)
    
    # C++ final round only
    cpp_final = cpp_data[-1]
    cpp_final_intensity = np.abs(cpp_final)**2
    ax3.plot(cpp_final_intensity, 'r-', linewidth=1, label='C++ Final Round')
    ax3.set_title('C++ Final Round (Round 100)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Intensity')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Python final state
    ax4.plot(python_intensity, 'b-', linewidth=1, label='Python Final State')
    ax4.set_title('Python Final State (After 100 Rounds)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Points')
    ax4.set_ylabel('Intensity')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add comparison text
    cpp_max = np.max(cpp_intensity)
    python_max = np.max(python_intensity)
    ratio = python_max / cpp_max if cpp_max > 0 else 0
    
    fig.suptitle(f'C++ vs Python Signal Comparison (First 100 Rounds)\n'
                 f'C++ max: {cpp_max:.2e}, Python max: {python_max:.2e}, Ratio: {ratio:.3f}',
                 fontsize=18, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Enhanced comparison plot saved to: {output_file}")
    return ratio

def main():
    """Main comparison function."""
    logger = get_logger()
    
    # Paths
    cpp_data_dir = "verify/first"
    output_file = "output/plots/enhanced_cpp_vs_python_comparison.png"
    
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
        
        # Get Python final state
        python_data = python_simulator.fields.As.cpu().numpy()
        
        # Create enhanced comparison plot
        logger.info("Creating enhanced comparison plot...")
        ratio = create_enhanced_comparison_plot(cpp_data, python_data, output_file)
        
        # Summary
        logger.info(f"\n📊 Enhanced Comparison Summary:")
        logger.info(f"  Plot file: {output_file}")
        logger.info(f"  C++ max intensity: {np.max(np.abs(cpp_data)**2):.2e}")
        logger.info(f"  Python max intensity: {np.max(np.abs(python_data)**2):.2e}")
        logger.info(f"  Python/C++ ratio: {ratio:.3f}")
        logger.info(f"  This is a difference of {abs(np.log10(ratio)):.1f} orders of magnitude")
        
        # Show the original plot too
        original_plot = "output/plots/cpp_vs_python_first_100_rounds.png"
        if os.path.exists(original_plot):
            logger.info(f"  Original plot also available: {original_plot}")
            
    except Exception as e:
        logger.error(f"Error during comparison: {e}")
        raise

if __name__ == "__main__":
    main()
