#!/usr/bin/env python3
"""
Detailed analysis of the first few round trips to understand signal field decay.
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

def detailed_round_trip_analysis():
    """Analyze each step of the first round trip in detail."""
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
    
    logger.info("🔍 Detailed Round Trip Analysis:")
    logger.info("=" * 60)
    
    # Analyze initial state
    logger.info("\n📊 Initial State:")
    logger.info(f"  Pump max: {torch.max(torch.abs(fields.Ap)).item():.6e}")
    logger.info(f"  Signal max: {torch.max(torch.abs(fields.As)).item():.6e}")
    logger.info(f"  Idler max: {torch.max(torch.abs(fields.Ai)).item():.6e}")
    
    # Run SSFM through crystal
    logger.info("\n🔄 Running SSFM through crystal...")
    solver.ssfm()
    
    logger.info("\n📊 After SSFM:")
    logger.info(f"  Pump max: {torch.max(torch.abs(fields.Ap)).item():.6e}")
    logger.info(f"  Signal max: {torch.max(torch.abs(fields.As)).item():.6e}")
    logger.info(f"  Idler max: {torch.max(torch.abs(fields.Ai)).item():.6e}")
    
    # Apply cavity effects
    logger.info("\n🔄 Applying cavity effects...")
    
    if solver.cavity:
        # Apply intracavity elements
        if solver.cavity.gdd:
            logger.info("  Applying GDD compensation...")
            fields.As = solver.cavity.apply_gdd_compensation(fields.As, fields.w)
            fields.Ai = solver.cavity.apply_gdd_compensation(fields.Ai, fields.w)
        
        if solver.cavity.satabs:
            logger.info("  Applying saturable absorber...")
            fields.As = solver.cavity.apply_saturable_absorber(fields.As, solver.cavity.trt)
            fields.Ai = solver.cavity.apply_saturable_absorber(fields.Ai, solver.cavity.trt)
        
        # Apply boundary conditions for resonant fields
        if fields.res_fields[1]:  # Signal resonant
            logger.info("  Applying signal reflectivity...")
            fields.As = solver.cavity.apply_reflectivity(fields.As)
        if fields.res_fields[2]:  # Idler resonant
            logger.info("  Applying idler reflectivity...")
            fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
    
    logger.info("\n📊 After Cavity Effects:")
    logger.info(f"  Pump max: {torch.max(torch.abs(fields.Ap)).item():.6e}")
    logger.info(f"  Signal max: {torch.max(torch.abs(fields.As)).item():.6e}")
    logger.info(f"  Idler max: {torch.max(torch.abs(fields.Ai)).item():.6e}")
    
    # Repump with continuous wave
    logger.info("\n🔄 Repumping with continuous wave...")
    if solver.cavity:
        fields.cw_field(fields.power)
    
    logger.info("\n📊 After Repumping:")
    logger.info(f"  Pump max: {torch.max(torch.abs(fields.Ap)).item():.6e}")
    logger.info(f"  Signal max: {torch.max(torch.abs(fields.As)).item():.6e}")
    logger.info(f"  Idler max: {torch.max(torch.abs(fields.Ai)).item():.6e}")
    
    # Check if signal field is exactly zero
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
    fields = detailed_round_trip_analysis()
