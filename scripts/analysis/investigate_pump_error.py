#!/usr/bin/env python3
"""
Investigate the pump field error calculation issue.
"""

import os
import sys
import numpy as np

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

def main():
    logger = get_logger()
    
    cpp_data_dir = "verify/first"
    
    # Load C++ data for round trip 0
    cpp_pump_r = load_cpp_data(cpp_data_dir, 'pump', 0, 'r')
    cpp_pump_i = load_cpp_data(cpp_data_dir, 'pump', 0, 'i')
    
    if cpp_pump_r is None or cpp_pump_i is None:
        logger.error("Could not load C++ pump data")
        return 1
    
    # Convert to complex
    cpp_pump = cpp_pump_r + 1j * cpp_pump_i
    
    # Python values from the comparison (approximate)
    python_pump_max = 8.216730e-01
    cpp_pump_max = 8.216708e-01
    
    logger.info("🔍 Pump Field Error Investigation")
    logger.info("=" * 50)
    
    logger.info(f"Python pump max: {python_pump_max:.10e}")
    logger.info(f"C++ pump max:    {cpp_pump_max:.10e}")
    
    # Calculate actual difference
    actual_diff = abs(python_pump_max - cpp_pump_max)
    actual_relative_error = actual_diff / cpp_pump_max
    
    logger.info(f"Actual difference: {actual_diff:.10e}")
    logger.info(f"Actual relative error: {actual_relative_error:.2e}")
    
    # Check C++ data statistics
    logger.info(f"\nC++ pump data statistics:")
    logger.info(f"  Min: {np.min(np.abs(cpp_pump)):.10e}")
    logger.info(f"  Max: {np.max(np.abs(cpp_pump)):.10e}")
    logger.info(f"  Mean: {np.mean(np.abs(cpp_pump)):.10e}")
    logger.info(f"  Std: {np.std(np.abs(cpp_pump)):.10e}")
    
    # Check if there's a scaling issue
    logger.info(f"\nChecking for scaling issues:")
    logger.info(f"  Python/C++ ratio: {python_pump_max / cpp_pump_max:.10f}")
    
    # Look at first few values
    logger.info(f"\nFirst 10 C++ pump values (real part):")
    for i in range(min(10, len(cpp_pump_r))):
        logger.info(f"  [{i:2d}]: {cpp_pump_r[i]:.10e}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
