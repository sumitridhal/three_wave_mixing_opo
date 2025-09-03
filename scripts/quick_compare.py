#!/usr/bin/env python3
"""
Quick comparison between Python and C++ implementations for first 5 round trips.
"""

import os
import numpy as np
import sys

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

def run_python_quick_simulation(rounds=5):
    """Run Python simulation for just a few round trips."""
    logger = get_logger()
    
    # Setup simulator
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
    
    logger.info("🔄 Running Python simulation for 5 round trips...")
    
    # Run simulation with data collection
    for round_trip in range(rounds):
        logger.info(f"  Round trip {round_trip + 1}/{rounds}")
        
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
        
        # Store field data
        field_data[round_trip] = {
            'pump': fields.Ap.detach().cpu().numpy(),
            'signal': fields.As.detach().cpu().numpy(),
            'idler': fields.Ai.detach().cpu().numpy()
        }
        
        # Print field statistics
        pump_max = np.max(np.abs(field_data[round_trip]['pump']))
        signal_max = np.max(np.abs(field_data[round_trip]['signal']))
        idler_max = np.max(np.abs(field_data[round_trip]['idler']))
        
        logger.info(f"    Pump max: {pump_max:.6e}")
        logger.info(f"    Signal max: {signal_max:.6e}")
        logger.info(f"    Idler max: {idler_max:.6e}")
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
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
    stats = {
        'round_trip': round_trip,
        'pump': {
            'python_max': np.max(np.abs(python_pump)),
            'cpp_max': np.max(np.abs(cpp_pump)),
            'diff_max': np.max(pump_diff),
            'diff_mean': np.mean(pump_diff),
            'relative_error': np.max(pump_diff) / np.max(np.abs(cpp_pump))
        },
        'signal': {
            'python_max': np.max(np.abs(python_signal)),
            'cpp_max': np.max(np.abs(cpp_signal)),
            'diff_max': np.max(signal_diff),
            'diff_mean': np.mean(signal_diff),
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
    
    logger.info("🚀 Quick Python vs C++ Comparison (5 round trips)")
    logger.info("=" * 60)
    
    # Run Python simulation
    python_data = run_python_quick_simulation(rounds=5)
    
    logger.info("\n📊 Comparing Python vs C++ output...")
    logger.info("=" * 60)
    
    # Compare data for each round trip
    for round_trip in range(5):
        if round_trip in python_data:
            stats = compare_round_trip(python_data[round_trip], cpp_data_dir, round_trip)
            if stats:
                logger.info(f"\nRound Trip {round_trip + 1}:")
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
    
    logger.info("\n✅ Quick comparison completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
