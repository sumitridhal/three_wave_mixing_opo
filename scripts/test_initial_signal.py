#!/usr/bin/env python3
"""
Test script to compare initial signal field values between Python and C++.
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

def main():
    """Main test function."""
    logger = get_logger()
    set_verbose(False)
    
    logger.info("🔍 Testing Initial Signal Field Values")
    logger.info("=" * 50)
    
    # Setup Python simulation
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
    
    logger.info("📊 Python Initial Signal Field:")
    python_signal = fields.As.detach().cpu().numpy()
    logger.info(f"  Max amplitude: {np.max(np.abs(python_signal)):.6e}")
    logger.info(f"  Mean amplitude: {np.mean(np.abs(python_signal)):.6e}")
    logger.info(f"  Std amplitude: {np.std(np.abs(python_signal)):.6e}")
    logger.info(f"  Min amplitude: {np.min(np.abs(python_signal)):.6e}")
    logger.info(f"  First 5 values: {python_signal[:5]}")
    logger.info("")
    
    # Load C++ input signal data
    cpp_data_dir = "../cpp/headers"
    signal_r_file = os.path.join(cpp_data_dir, "input_signal_r.dat")
    signal_i_file = os.path.join(cpp_data_dir, "input_signal_i.dat")
    
    if os.path.exists(signal_r_file) and os.path.exists(signal_i_file):
        signal_r_data = np.loadtxt(signal_r_file, dtype=np.float64)
        signal_i_data = np.loadtxt(signal_i_file, dtype=np.float64)
        cpp_signal = signal_r_data + 1j * signal_i_data
        
        logger.info("📊 C++ Input Signal Field:")
        logger.info(f"  Max amplitude: {np.max(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Mean amplitude: {np.mean(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Std amplitude: {np.std(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Min amplitude: {np.min(np.abs(cpp_signal)):.6e}")
        logger.info(f"  First 5 values: {cpp_signal[:5]}")
        logger.info("")
        
        # Compare
        logger.info("📊 Comparison:")
        logger.info(f"  Python/C++ max ratio: {np.max(np.abs(python_signal)) / np.max(np.abs(cpp_signal)):.6f}")
        logger.info(f"  Python/C++ mean ratio: {np.mean(np.abs(python_signal)) / np.mean(np.abs(cpp_signal)):.6f}")
        logger.info(f"  Python/C++ std ratio: {np.std(np.abs(python_signal)) / np.std(np.abs(cpp_signal)):.6f}")
        
        # Check if they're identical
        if np.allclose(python_signal, cpp_signal, rtol=1e-10):
            logger.info("✅ Python and C++ initial signal fields are identical!")
        else:
            logger.info("❌ Python and C++ initial signal fields are different!")
            
            # Find differences
            diff = np.abs(python_signal - cpp_signal)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            logger.info(f"  Max difference: {max_diff:.6e}")
            logger.info(f"  Mean difference: {mean_diff:.6e}")
            logger.info(f"  Relative difference: {max_diff / np.max(np.abs(cpp_signal)):.6e}")
    
    # Now run one round trip and compare
    logger.info("\n🔄 Running one round trip...")
    
    # Setup cavity and solver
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
    
    solver = simulator.setup_solver()
    
    # Run one round trip
    solver.ssfm()
    
    # Apply cavity effects
    if solver.cavity:
        if solver.cavity.gdd:
            fields.As = solver.cavity.apply_gdd_compensation(fields.As, fields.w)
            fields.Ai = solver.cavity.apply_gdd_compensation(fields.Ai, fields.w)
        
        if solver.cavity.satabs:
            fields.As = solver.cavity.apply_saturable_absorber(fields.As, solver.cavity.trt)
            fields.Ai = solver.cavity.apply_saturable_absorber(fields.Ai, solver.cavity.trt)
        
        if fields.res_fields[1]:  # Signal resonant
            fields.As = solver.cavity.apply_reflectivity(fields.As)
        if fields.res_fields[2]:  # Idler resonant
            fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
    
    # Repump
    if solver.cavity:
        fields.cw_field(fields.power)
    
    logger.info("📊 Python After One Round Trip:")
    python_after = fields.As.detach().cpu().numpy()
    logger.info(f"  Max amplitude: {np.max(np.abs(python_after)):.6e}")
    logger.info(f"  Mean amplitude: {np.mean(np.abs(python_after)):.6e}")
    logger.info(f"  Std amplitude: {np.std(np.abs(python_after)):.6e}")
    logger.info(f"  Min amplitude: {np.min(np.abs(python_after)):.6e}")
    logger.info("")
    
    # Load C++ output for round trip 0
    cpp_output_dir = "../verify/first"
    cpp_signal_r = load_cpp_data(cpp_output_dir, 'signal', 0, 'r')
    cpp_signal_i = load_cpp_data(cpp_output_dir, 'signal', 0, 'i')
    
    if cpp_signal_r is not None and cpp_signal_i is not None:
        cpp_after = cpp_signal_r + 1j * cpp_signal_i
        
        logger.info("📊 C++ After One Round Trip:")
        logger.info(f"  Max amplitude: {np.max(np.abs(cpp_after)):.6e}")
        logger.info(f"  Mean amplitude: {np.mean(np.abs(cpp_after)):.6e}")
        logger.info(f"  Std amplitude: {np.std(np.abs(cpp_after)):.6e}")
        logger.info(f"  Min amplitude: {np.min(np.abs(cpp_after)):.6e}")
        logger.info("")
        
        # Compare after one round trip
        logger.info("📊 Comparison After One Round Trip:")
        logger.info(f"  Python/C++ max ratio: {np.max(np.abs(python_after)) / np.max(np.abs(cpp_after)):.6f}")
        logger.info(f"  Python/C++ mean ratio: {np.mean(np.abs(python_after)) / np.mean(np.abs(cpp_after)):.6f}")
        logger.info(f"  Python/C++ std ratio: {np.std(np.abs(python_after)) / np.std(np.abs(cpp_after)):.6f}")
        
        # Check if they're identical
        if np.allclose(python_after, cpp_after, rtol=1e-10):
            logger.info("✅ Python and C++ fields are identical after one round trip!")
        else:
            logger.info("❌ Python and C++ fields are different after one round trip!")
            
            # Find differences
            diff = np.abs(python_after - cpp_after)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            logger.info(f"  Max difference: {max_diff:.6e}")
            logger.info(f"  Mean difference: {mean_diff:.6e}")
            logger.info(f"  Relative difference: {max_diff / np.max(np.abs(cpp_after)):.6e}")
    
    logger.info("\n✅ Test completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
