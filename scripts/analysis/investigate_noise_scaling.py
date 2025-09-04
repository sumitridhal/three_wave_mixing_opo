#!/usr/bin/env python3
"""
Investigate noise initialization and field scaling differences.
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

def load_cpp_noise_data():
    """Load C++ noise data from input files."""
    cpp_data_dir = "../cpp/headers"
    
    # Load C++ input signal data
    signal_r_file = os.path.join(cpp_data_dir, "input_signal_r.dat")
    signal_i_file = os.path.join(cpp_data_dir, "input_signal_i.dat")
    
    if not os.path.exists(signal_r_file) or not os.path.exists(signal_i_file):
        print(f"Could not find C++ input signal files in {cpp_data_dir}")
        return None, None
    
    try:
        signal_r = np.loadtxt(signal_r_file, dtype=np.float64)
        signal_i = np.loadtxt(signal_i_file, dtype=np.float64)
        cpp_signal = signal_r + 1j * signal_i
        return cpp_signal, (signal_r, signal_i)
    except Exception as e:
        print(f"Error loading C++ input signal data: {e}")
        return None, None

def analyze_noise_initialization():
    """Analyze noise initialization in detail."""
    logger = get_logger()
    set_verbose(False)
    
    logger.info("🔍 Analyzing Noise Initialization")
    logger.info("=" * 50)
    
    # Load C++ noise data
    cpp_signal, cpp_raw = load_cpp_noise_data()
    if cpp_signal is not None:
        logger.info("📊 C++ Input Signal Statistics:")
        logger.info(f"  Max amplitude: {np.max(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Mean amplitude: {np.mean(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Std amplitude: {np.std(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Min amplitude: {np.min(np.abs(cpp_signal)):.6e}")
        logger.info(f"  Array size: {len(cpp_signal)}")
        logger.info(f"  Real part range: [{np.min(cpp_raw[0]):.6e}, {np.max(cpp_raw[0]):.6e}]")
        logger.info(f"  Imag part range: [{np.min(cpp_raw[1]):.6e}, {np.max(cpp_raw[1]):.6e}]")
        logger.info("")
    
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
    
    logger.info("📊 Python Initial Signal Statistics:")
    python_signal = fields.As.detach().cpu().numpy()
    logger.info(f"  Max amplitude: {np.max(np.abs(python_signal)):.6e}")
    logger.info(f"  Mean amplitude: {np.mean(np.abs(python_signal)):.6e}")
    logger.info(f"  Std amplitude: {np.std(np.abs(python_signal)):.6e}")
    logger.info(f"  Min amplitude: {np.min(np.abs(python_signal)):.6e}")
    logger.info(f"  Array size: {len(python_signal)}")
    logger.info("")
    
    # Compare if we have C++ data
    if cpp_signal is not None:
        logger.info("📊 Comparison:")
        ratio_max = np.max(np.abs(python_signal)) / np.max(np.abs(cpp_signal))
        ratio_mean = np.mean(np.abs(python_signal)) / np.mean(np.abs(cpp_signal))
        logger.info(f"  Python/C++ max ratio: {ratio_max:.3f}")
        logger.info(f"  Python/C++ mean ratio: {ratio_mean:.3f}")
        logger.info("")
        
        # Check if sizes match
        if len(python_signal) != len(cpp_signal):
            logger.warning(f"⚠️  Size mismatch: Python={len(python_signal)}, C++={len(cpp_signal)}")
        else:
            logger.info("✅ Array sizes match")
    
    # Test different noise levels
    logger.info("🧪 Testing Different Noise Levels:")
    test_levels = [1e-15, 1e-16, 1e-17, 1e-18]
    
    for noise_level in test_levels:
        # Create a test field with specific noise level
        test_field = fields.As.clone()
        fields.noise_generator(test_field, noise_level=noise_level)
        test_signal = test_field.detach().cpu().numpy()
        
        logger.info(f"  Noise level {noise_level:.0e}:")
        logger.info(f"    Max: {np.max(np.abs(test_signal)):.6e}")
        logger.info(f"    Mean: {np.mean(np.abs(test_signal)):.6e}")
        
        if cpp_signal is not None:
            ratio = np.max(np.abs(test_signal)) / np.max(np.abs(cpp_signal))
            logger.info(f"    Ratio to C++: {ratio:.3f}")
        logger.info("")
    
    # Check the noise_generator implementation
    logger.info("🔧 Noise Generator Analysis:")
    logger.info("  Current default noise_level: 1e-15")
    
    # Test the actual noise generation process
    import torch
    noise_level = 1e-15
    field_size = len(fields.As)
    
    # Generate noise manually to understand the process
    real_noise = torch.randn(field_size, dtype=DTYPE, device=DEVICE) * noise_level
    imag_noise = torch.randn(field_size, dtype=DTYPE, device=DEVICE) * noise_level
    manual_noise = (real_noise + 1j * imag_noise).to(CDTYPE)
    
    manual_signal = manual_noise.detach().cpu().numpy()
    logger.info(f"  Manual noise generation (level {noise_level:.0e}):")
    logger.info(f"    Max: {np.max(np.abs(manual_signal)):.6e}")
    logger.info(f"    Mean: {np.mean(np.abs(manual_signal)):.6e}")
    logger.info(f"    Std: {np.std(np.abs(manual_signal)):.6e}")
    
    if cpp_signal is not None:
        ratio = np.max(np.abs(manual_signal)) / np.max(np.abs(cpp_signal))
        logger.info(f"    Ratio to C++: {ratio:.3f}")
    
    # Check if there's a scaling factor in the C++ noise generation
    logger.info("\n🔍 C++ Noise Generation Analysis:")
    if cpp_signal is not None:
        # Calculate what noise level would produce the C++ results
        cpp_max = np.max(np.abs(cpp_signal))
        cpp_mean = np.mean(np.abs(cpp_signal))
        
        # For Gaussian noise, the relationship is:
        # max ≈ 3-4 * std, mean ≈ 0.8 * std
        # So std ≈ max / 3.5
        estimated_std = cpp_max / 3.5
        estimated_noise_level = estimated_std
        
        logger.info(f"  C++ max amplitude: {cpp_max:.6e}")
        logger.info(f"  C++ mean amplitude: {cpp_mean:.6e}")
        logger.info(f"  Estimated C++ noise level: {estimated_noise_level:.6e}")
        logger.info(f"  Ratio to Python default: {estimated_noise_level / 1e-15:.3f}")
        
        # Test with the estimated noise level
        test_field_est = fields.As.clone()
        fields.noise_generator(test_field_est, noise_level=estimated_noise_level)
        test_signal_est = test_field_est.detach().cpu().numpy()
        
        logger.info(f"  Test with estimated level {estimated_noise_level:.6e}:")
        logger.info(f"    Max: {np.max(np.abs(test_signal_est)):.6e}")
        logger.info(f"    Mean: {np.mean(np.abs(test_signal_est)):.6e}")
        
        ratio_est = np.max(np.abs(test_signal_est)) / np.max(np.abs(cpp_signal))
        logger.info(f"    Ratio to C++: {ratio_est:.3f}")

def main():
    """Main analysis function."""
    logger = get_logger()
    
    try:
        analyze_noise_initialization()
        logger.info("\n✅ Noise initialization analysis completed!")
        return 0
    except Exception as e:
        logger.error(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
