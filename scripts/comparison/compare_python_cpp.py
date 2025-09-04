#!/usr/bin/env python3
"""
Compare Python implementation output with C++ output from verify/first folder.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.crystals import MgOsPPLT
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

def run_python_simulation(rounds=100):
    """Run Python simulation and return field data."""
    logger = get_logger()
    
    # Setup simulator
    simulator = OPOSimulator()
    
    # Setup crystal
    crystal = simulator.setup_crystal(
        Lcr=1000.0,  # 1mm crystal length
        T=150.0,     # 150°C temperature
        Lambda=31.0, # 31μm period
        lp=1.064,    # Pump wavelength
        ls=1.55,     # Signal wavelength
        li=3.2       # Idler wavelength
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
    
    # Run simulation with data collection
    for round_trip in range(rounds):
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
        
        # Store field data for specific round trips
        if round_trip in [0, 10, 25, 50, 75, 99]:
            field_data[round_trip] = {
                'pump': fields.Ap.detach().cpu().numpy(),
                'signal': fields.As.detach().cpu().numpy(),
                'idler': fields.Ai.detach().cpu().numpy()
            }
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
    return field_data

def compare_field_data(python_data, cpp_data_dir, round_trip):
    """Compare Python and C++ field data for a specific round trip."""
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
    stats = {
        'round_trip': round_trip,
        'pump': {
            'python_max': np.max(np.abs(python_pump)),
            'cpp_max': np.max(np.abs(cpp_pump)),
            'diff_max': np.max(pump_diff),
            'diff_mean': np.mean(pump_diff),
            'diff_std': np.std(pump_diff),
            'relative_error': np.max(pump_diff) / np.max(np.abs(cpp_pump))
        },
        'signal': {
            'python_max': np.max(np.abs(python_signal)),
            'cpp_max': np.max(np.abs(cpp_signal)),
            'diff_max': np.max(signal_diff),
            'diff_mean': np.mean(signal_diff),
            'diff_std': np.std(signal_diff),
            'relative_error': np.max(signal_diff) / np.max(np.abs(cpp_signal)) if np.max(np.abs(cpp_signal)) > 0 else 0
        }
    }
    
    return stats

def main():
    """Main comparison function."""
    logger = get_logger()
    set_verbose(False)  # Disable verbose for faster execution
    
    cpp_data_dir = "../verify/first"
    
    if not os.path.exists(cpp_data_dir):
        logger.error(f"C++ data directory {cpp_data_dir} not found!")
        return 1
    
    logger.info("🔄 Running Python simulation for comparison...")
    python_data = run_python_simulation(rounds=100)
    
    logger.info("📊 Comparing Python vs C++ output...")
    logger.info("")
    
    # Compare data for different round trips
    comparison_results = []
    
    for round_trip in [0, 10, 25, 50, 75, 99]:
        if round_trip in python_data:
            stats = compare_field_data(python_data[round_trip], cpp_data_dir, round_trip)
            if stats:
                comparison_results.append(stats)
                
                logger.info(f"Round Trip {round_trip:2d} Comparison:")
                logger.info(f"  Pump:")
                logger.info(f"    Python max: {stats['pump']['python_max']:.6e}")
                logger.info(f"    C++ max:    {stats['pump']['cpp_max']:.6e}")
                logger.info(f"    Diff max:   {stats['pump']['diff_max']:.6e}")
                logger.info(f"    Rel error:  {stats['pump']['relative_error']:.2e}")
                logger.info(f"  Signal:")
                logger.info(f"    Python max: {stats['signal']['python_max']:.6e}")
                logger.info(f"    C++ max:    {stats['signal']['cpp_max']:.6e}")
                logger.info(f"    Diff max:   {stats['signal']['diff_max']:.6e}")
                logger.info(f"    Rel error:  {stats['signal']['relative_error']:.2e}")
                logger.info("")
    
    # Summary
    if comparison_results:
        pump_errors = [r['pump']['relative_error'] for r in comparison_results]
        signal_errors = [r['signal']['relative_error'] for r in comparison_results]
        
        logger.info("📈 Summary:")
        logger.info(f"  Pump relative errors: min={min(pump_errors):.2e}, max={max(pump_errors):.2e}, mean={np.mean(pump_errors):.2e}")
        logger.info(f"  Signal relative errors: min={min(signal_errors):.2e}, max={max(signal_errors):.2e}, mean={np.mean(signal_errors):.2e}")
        
        # Check if errors are acceptable (within numerical precision)
        max_pump_error = max(pump_errors)
        max_signal_error = max(signal_errors)
        
        if max_pump_error < 1e-10 and max_signal_error < 1e-10:
            logger.info("✅ Excellent agreement! Errors are within numerical precision.")
        elif max_pump_error < 1e-6 and max_signal_error < 1e-6:
            logger.info("✅ Good agreement! Errors are very small.")
        elif max_pump_error < 1e-3 and max_signal_error < 1e-3:
            logger.info("⚠️  Moderate agreement. Some differences detected.")
        else:
            logger.info("❌ Significant differences detected. Investigation needed.")
    
    logger.info("✅ Comparison completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
