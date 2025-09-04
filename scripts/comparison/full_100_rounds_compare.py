#!/usr/bin/env python3
"""
Full 100-round comparison between Python and C++ implementations.
"""

import os
import sys
import numpy as np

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

def run_python_100_rounds():
    """Run Python simulation for 100 round trips."""
    logger = get_logger()
    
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
    
    # Store field data for comparison
    field_data = {}
    
    logger.info("🔄 Running Python simulation for 100 round trips...")
    logger.info("This may take several minutes...")
    
    # Run simulation with data collection
    for round_trip in range(100):
        if round_trip % 10 == 0:
            logger.info(f"  Round trip {round_trip + 1}/100")
        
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
        
        # Store field data for specific round trips (every 10th round)
        if round_trip % 10 == 0 or round_trip in [0, 1, 2, 3, 4, 5, 95, 96, 97, 98, 99]:
            field_data[round_trip] = {
                'pump': fields.Ap.detach().cpu().numpy(),
                'signal': fields.As.detach().cpu().numpy(),
                'idler': fields.Ai.detach().cpu().numpy()
            }
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
    logger.info("✅ Python simulation completed!")
    return field_data

def compare_round_trip(python_data, cpp_data_dir, round_trip):
    """Compare Python and C++ data for a specific round trip."""
    logger = get_logger()
    
    # Load C++ data
    cpp_pump_r = load_cpp_data(cpp_data_dir, 'pump', round_trip, 'r')
    cpp_pump_i = load_cpp_data(cpp_data_dir, 'pump', round_trip, 'i')
    cpp_signal_r = load_cpp_data(cpp_data_dir, 'signal', round_trip, 'r')
    cpp_signal_i = load_cpp_data(cpp_data_dir, 'signal', round_trip, 'i')
    
    if any(data is None for data in [cpp_pump_r, cpp_pump_i, cpp_signal_r, cpp_signal_i]):
        logger.error(f"Could not load C++ data for round trip {round_trip}")
        return None
    
    # Convert to complex arrays
    cpp_pump = cpp_pump_r + 1j * cpp_pump_i
    cpp_signal = cpp_signal_r + 1j * cpp_signal_i
    
    # Get Python data
    python_pump = python_data['pump']
    python_signal = python_data['signal']
    
    # Calculate differences
    pump_diff = np.abs(python_pump - cpp_pump)
    signal_diff = np.abs(python_signal - cpp_signal)
    
    # Calculate statistics
    python_pump_max = np.max(np.abs(python_pump))
    cpp_pump_max = np.max(np.abs(cpp_pump))
    python_signal_max = np.max(np.abs(python_signal))
    cpp_signal_max = np.max(np.abs(cpp_signal))
    
    stats = {
        'round_trip': round_trip,
        'pump': {
            'python_max': python_pump_max,
            'cpp_max': cpp_pump_max,
            'diff_max': np.max(pump_diff),
            'diff_mean': np.mean(pump_diff),
            'relative_error': abs(python_pump_max - cpp_pump_max) / cpp_pump_max
        },
        'signal': {
            'python_max': python_signal_max,
            'cpp_max': cpp_signal_max,
            'diff_max': np.max(signal_diff),
            'diff_mean': np.mean(signal_diff),
            'relative_error': abs(python_signal_max - cpp_signal_max) / cpp_signal_max if cpp_signal_max > 0 else 0
        }
    }
    
    return stats

def main():
    """Main comparison function."""
    logger = get_logger()
    set_verbose(False)  # Disable verbose for faster execution
    
    cpp_data_dir = "verify/first"
    
    if not os.path.exists(cpp_data_dir):
        logger.error(f"C++ data directory {cpp_data_dir} not found!")
        return 1
    
    logger.info("🚀 Full 100-Round Python vs C++ Comparison")
    logger.info("=" * 60)
    
    # Run Python simulation
    python_data = run_python_100_rounds()
    
    logger.info("\n📊 Comparing Python vs C++ output...")
    logger.info("=" * 60)
    
    # Compare data for key round trips
    comparison_results = []
    key_rounds = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 96, 97, 98, 99]
    
    for round_trip in key_rounds:
        if round_trip in python_data:
            stats = compare_round_trip(python_data[round_trip], cpp_data_dir, round_trip)
            if stats:
                comparison_results.append(stats)
                
                logger.info(f"\nRound Trip {round_trip + 1:3d}:")
                logger.info(f"  Pump:")
                logger.info(f"    Python: {stats['pump']['python_max']:.6e}")
                logger.info(f"    C++:    {stats['pump']['cpp_max']:.6e}")
                logger.info(f"    Diff:   {stats['pump']['diff_max']:.6e}")
                logger.info(f"    Rel:    {stats['pump']['relative_error']:.2e}")
                logger.info(f"  Signal:")
                logger.info(f"    Python: {stats['signal']['python_max']:.6e}")
                logger.info(f"    C++:    {stats['signal']['cpp_max']:.6e}")
                logger.info(f"    Diff:   {stats['signal']['diff_max']:.6e}")
                logger.info(f"    Rel:    {stats['signal']['relative_error']:.2e}")
    
    # Summary statistics
    if comparison_results:
        pump_errors = [r['pump']['relative_error'] for r in comparison_results]
        signal_errors = [r['signal']['relative_error'] for r in comparison_results]
        
        logger.info("\n📈 Summary Statistics:")
        logger.info("=" * 60)
        logger.info(f"Pump field relative errors:")
        logger.info(f"  Min: {min(pump_errors):.2e}")
        logger.info(f"  Max: {max(pump_errors):.2e}")
        logger.info(f"  Mean: {np.mean(pump_errors):.2e}")
        logger.info(f"  Std: {np.std(pump_errors):.2e}")
        logger.info(f"\nSignal field relative errors:")
        logger.info(f"  Min: {min(signal_errors):.2e}")
        logger.info(f"  Max: {max(signal_errors):.2e}")
        logger.info(f"  Mean: {np.mean(signal_errors):.2e}")
        logger.info(f"  Std: {np.std(signal_errors):.2e}")
        
        # Overall assessment
        max_pump_error = max(pump_errors)
        max_signal_error = max(signal_errors)
        mean_pump_error = np.mean(pump_errors)
        mean_signal_error = np.mean(signal_errors)
        
        logger.info(f"\n🎯 Overall Assessment:")
        logger.info(f"  Pump field: {mean_pump_error:.2e} mean, {max_pump_error:.2e} max")
        logger.info(f"  Signal field: {mean_signal_error:.2e} mean, {max_signal_error:.2e} max")
        
        if max_pump_error < 1e-10 and max_signal_error < 1e-10:
            logger.info("✅ Excellent agreement! Errors are within numerical precision.")
        elif max_pump_error < 1e-6 and max_signal_error < 1e-6:
            logger.info("✅ Very good agreement! Errors are very small.")
        elif max_pump_error < 1e-3 and max_signal_error < 1e-3:
            logger.info("✅ Good agreement! Errors are small.")
        elif max_pump_error < 1e-1 and max_signal_error < 1e-1:
            logger.info("⚠️  Moderate agreement. Some differences detected.")
        else:
            logger.info("❌ Significant differences detected. Investigation needed.")
    
    logger.info("\n✅ Full 100-round comparison completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
