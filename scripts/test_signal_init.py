#!/usr/bin/env python3
"""
Test signal field initialization to understand the issue.
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

def test_signal_initialization():
    """Test how signal field is initialized."""
    logger = get_logger()
    set_verbose(False)
    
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
    
    # Check initial field values
    logger.info("🔍 Initial Field Values:")
    logger.info(f"  Pump max: {torch.max(torch.abs(fields.Ap)).item():.6e}")
    logger.info(f"  Signal max: {torch.max(torch.abs(fields.As)).item():.6e}")
    logger.info(f"  Idler max: {torch.max(torch.abs(fields.Ai)).item():.6e}")
    
    # Check if signal field is actually zero
    signal_zeros = torch.sum(fields.As == 0).item()
    logger.info(f"  Signal zero elements: {signal_zeros}/{SIZE}")
    
    # Check signal field statistics
    signal_real = torch.real(fields.As)
    signal_imag = torch.imag(fields.As)
    logger.info(f"  Signal real: min={torch.min(signal_real).item():.6e}, max={torch.max(signal_real).item():.6e}")
    logger.info(f"  Signal imag: min={torch.min(signal_imag).item():.6e}, max={torch.max(signal_imag).item():.6e}")
    
    return fields

if __name__ == "__main__":
    import torch
    fields = test_signal_initialization()
