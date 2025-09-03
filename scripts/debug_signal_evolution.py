#!/usr/bin/env python3
"""
Debug script to analyze signal field evolution in detail.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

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

def analyze_signal_evolution():
    """Analyze signal field evolution in detail."""
    logger = get_logger()
    set_verbose(False)
    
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
    
    logger.info("🔍 Analyzing signal field evolution...")
    
    # Store detailed evolution data
    evolution_data = {
        'round_trips': [],
        'python_signal_max': [],
        'python_signal_mean': [],
        'python_signal_std': [],
        'cpp_signal_max': [],
        'cpp_signal_mean': [],
        'cpp_signal_std': []
    }
    
    cpp_data_dir = "../verify/first"
    
    # Run simulation for 20 rounds with detailed tracking
    for round_trip in range(20):
        logger.info(f"Round trip {round_trip + 1}/20")
        
        # Store initial state
        if round_trip == 0:
            initial_signal = fields.As.detach().cpu().numpy()
            logger.info(f"  Initial signal max: {np.max(np.abs(initial_signal)):.6e}")
            logger.info(f"  Initial signal mean: {np.mean(np.abs(initial_signal)):.6e}")
            logger.info(f"  Initial signal std: {np.std(np.abs(initial_signal)):.6e}")
        
        # Run SSFM through crystal
        solver.ssfm()
        
        # Store after SSFM
        after_ssfm_signal = fields.As.detach().cpu().numpy()
        logger.info(f"  After SSFM signal max: {np.max(np.abs(after_ssfm_signal)):.6e}")
        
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
        
        # Store after cavity
        after_cavity_signal = fields.As.detach().cpu().numpy()
        logger.info(f"  After cavity signal max: {np.max(np.abs(after_cavity_signal)):.6e}")
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
        
        # Store after repumping
        after_repump_signal = fields.As.detach().cpu().numpy()
        logger.info(f"  After repump signal max: {np.max(np.abs(after_repump_signal)):.6e}")
        
        # Load C++ data for comparison
        cpp_signal_r = load_cpp_data(cpp_data_dir, 'signal', round_trip, 'r')
        cpp_signal_i = load_cpp_data(cpp_data_dir, 'signal', round_trip, 'i')
        
        if cpp_signal_r is not None and cpp_signal_i is not None:
            cpp_signal = cpp_signal_r + 1j * cpp_signal_i
            
            # Store evolution data
            evolution_data['round_trips'].append(round_trip + 1)
            evolution_data['python_signal_max'].append(np.max(np.abs(after_repump_signal)))
            evolution_data['python_signal_mean'].append(np.mean(np.abs(after_repump_signal)))
            evolution_data['python_signal_std'].append(np.std(np.abs(after_repump_signal)))
            evolution_data['cpp_signal_max'].append(np.max(np.abs(cpp_signal)))
            evolution_data['cpp_signal_mean'].append(np.mean(np.abs(cpp_signal)))
            evolution_data['cpp_signal_std'].append(np.std(np.abs(cpp_signal)))
            
            # Calculate differences
            signal_diff = np.abs(after_repump_signal - cpp_signal)
            max_diff = np.max(signal_diff)
            mean_diff = np.mean(signal_diff)
            relative_error = max_diff / np.max(np.abs(cpp_signal)) if np.max(np.abs(cpp_signal)) > 0 else 0
            
            logger.info(f"  C++ signal max: {np.max(np.abs(cpp_signal)):.6e}")
            logger.info(f"  Max difference: {max_diff:.6e}")
            logger.info(f"  Mean difference: {mean_diff:.6e}")
            logger.info(f"  Relative error: {relative_error:.2e}")
            
            # Check for specific patterns
            if round_trip < 5:
                logger.info(f"  Python signal range: [{np.min(np.abs(after_repump_signal)):.6e}, {np.max(np.abs(after_repump_signal)):.6e}]")
                logger.info(f"  C++ signal range: [{np.min(np.abs(cpp_signal)):.6e}, {np.max(np.abs(cpp_signal)):.6e}]")
                
                # Check for zero elements
                python_zeros = np.sum(np.abs(after_repump_signal) < 1e-20)
                cpp_zeros = np.sum(np.abs(cpp_signal) < 1e-20)
                logger.info(f"  Python zeros: {python_zeros}/{len(after_repump_signal)}")
                logger.info(f"  C++ zeros: {cpp_zeros}/{len(cpp_signal)}")
        
        logger.info("")
    
    # Plot evolution
    if evolution_data['round_trips']:
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Signal max evolution
        plt.subplot(2, 2, 1)
        plt.semilogy(evolution_data['round_trips'], evolution_data['python_signal_max'], 'b-o', label='Python', markersize=4)
        plt.semilogy(evolution_data['round_trips'], evolution_data['cpp_signal_max'], 'r-s', label='C++', markersize=4)
        plt.xlabel('Round Trip')
        plt.ylabel('Signal Max Amplitude')
        plt.title('Signal Field Maximum Evolution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Signal mean evolution
        plt.subplot(2, 2, 2)
        plt.semilogy(evolution_data['round_trips'], evolution_data['python_signal_mean'], 'b-o', label='Python', markersize=4)
        plt.semilogy(evolution_data['round_trips'], evolution_data['cpp_signal_mean'], 'r-s', label='C++', markersize=4)
        plt.xlabel('Round Trip')
        plt.ylabel('Signal Mean Amplitude')
        plt.title('Signal Field Mean Evolution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Relative error evolution
        plt.subplot(2, 2, 3)
        relative_errors = []
        for i in range(len(evolution_data['round_trips'])):
            if evolution_data['cpp_signal_max'][i] > 0:
                rel_err = abs(evolution_data['python_signal_max'][i] - evolution_data['cpp_signal_max'][i]) / evolution_data['cpp_signal_max'][i]
                relative_errors.append(rel_err)
            else:
                relative_errors.append(0)
        
        plt.semilogy(evolution_data['round_trips'], relative_errors, 'g-o', markersize=4)
        plt.xlabel('Round Trip')
        plt.ylabel('Relative Error')
        plt.title('Signal Field Relative Error Evolution')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Ratio evolution
        plt.subplot(2, 2, 4)
        ratios = []
        for i in range(len(evolution_data['round_trips'])):
            if evolution_data['cpp_signal_max'][i] > 0:
                ratio = evolution_data['python_signal_max'][i] / evolution_data['cpp_signal_max'][i]
                ratios.append(ratio)
            else:
                ratios.append(1)
        
        plt.plot(evolution_data['round_trips'], ratios, 'm-o', markersize=4)
        plt.xlabel('Round Trip')
        plt.ylabel('Python/C++ Ratio')
        plt.title('Signal Field Ratio Evolution')
        plt.axhline(y=1, color='k', linestyle='--', alpha=0.5)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('signal_evolution_analysis.png', dpi=150, bbox_inches='tight')
        logger.info("📊 Signal evolution plots saved to 'signal_evolution_analysis.png'")
        
        # Print summary statistics
        logger.info("\n📈 Signal Evolution Summary:")
        logger.info(f"  Python signal range: [{min(evolution_data['python_signal_max']):.6e}, {max(evolution_data['python_signal_max']):.6e}]")
        logger.info(f"  C++ signal range: [{min(evolution_data['cpp_signal_max']):.6e}, {max(evolution_data['cpp_signal_max']):.6e}]")
        logger.info(f"  Average ratio: {np.mean(ratios):.3f}")
        logger.info(f"  Ratio std: {np.std(ratios):.3f}")
        logger.info(f"  Average relative error: {np.mean(relative_errors):.2e}")

def main():
    """Main analysis function."""
    logger = get_logger()
    
    logger.info("🔍 Signal Field Evolution Analysis")
    logger.info("=" * 50)
    
    try:
        analyze_signal_evolution()
        logger.info("\n✅ Analysis completed successfully!")
        return 0
    except Exception as e:
        logger.error(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
