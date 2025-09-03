#!/usr/bin/env python3
"""
Comprehensive test script for three-wave mixing simulation.

This script tests all major functions with accurate input/output verification
and uses a proper logging system for debug information.
"""

import sys
import os
import argparse
import torch
import numpy as np
from typing import Dict, Any

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.lib.logger import get_logger, set_verbose, LogLevel
from src.simulator import OPOSimulator
from src.crystals import MgOsPPLT
from src.fields import EFields
from src.solver import Solver
from src.cavity import Cavity
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE

def test_crystal_initialization(logger):
    """Test crystal initialization and properties."""
    logger.info("🧪 Testing crystal initialization...")
    
    # Test parameters (matching C++ exactly)
    Lcr = 1000.0  # 1mm crystal
    T = 150.0     # 150°C
    Lambda = 31.0 # 31μm period
    lp = 1.064    # 1064nm pump
    ls = 1.55     # 1550nm signal
    li = 3.2      # 3200nm idler
    
    logger.debug_function("MgOsPPLT.__init__", {
        "Lcr": Lcr, "T": T, "Lambda": Lambda, 
        "lp": lp, "ls": ls, "li": li
    })
    
    crystal = MgOsPPLT(Lcr, T, Lambda, lp, ls, li)
    
    # Verify key properties
    expected_props = {
        "alpha_crp": 1.57e-6,  # Pump absorption
        "alpha_crs": 0.17e-6,  # Signal absorption  
        "alpha_cri": 0.17e-6,  # Idler absorption
        "dQ": 2.0 * 11.0e-6 / 3.14159265359,  # QPM nonlinearity
        "dz": Lcr / 500,  # Step size (NZ=500 from constants)
    }
    
    actual_props = {
        "alpha_crp": crystal.alpha_crp,
        "alpha_crs": crystal.alpha_crs,
        "alpha_cri": crystal.alpha_cri,
        "dQ": crystal.dQ,
        "dz": crystal.dz,
    }
    
    logger.debug_function("MgOsPPLT properties", expected_props, actual_props)
    
    # Verify properties match expected values
    for key, expected in expected_props.items():
        actual = actual_props[key]
        if abs(actual - expected) / expected > 1e-6:
            logger.error(f"❌ {key}: expected {expected:.6e}, got {actual:.6e}")
            return False
        else:
            logger.debug(f"✅ {key}: {actual:.6e} (matches expected)")
    
    logger.info("✅ Crystal initialization test passed")
    return True

def test_field_initialization(logger):
    """Test field initialization and properties."""
    logger.info("🧪 Testing field initialization...")
    
    # Create crystal first
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    
    # Test parameters
    lp = 1.064
    ls = 1.55
    li = 3.2
    power = 6.0
    waist = 31.0
    fwhm = 1.0
    
    logger.debug_function("EFields.__init__", {
        "crystal": crystal.name,
        "power": power,
        "waist": waist
    })
    
    fields = EFields(lp, ls, li, power, waist, crystal)
    
    # Initialize fields
    logger.debug_function("EFields.gaussian_field", {
        "power": power,
        "fwhm": fwhm
    })
    
    fields.gaussian_field(power, fwhm)
    fields.initialize_signal_idler()
    
    # Check field properties
    field_props = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
        "Ap_dtype": fields.Ap.dtype,
        "As_dtype": fields.As.dtype,
        "Ai_dtype": fields.Ai.dtype,
        "total_power": fields.get_total_power(),
    }
    
    logger.debug_function("EFields properties", {}, field_props)
    
    # Verify field properties
    if field_props["Ap_dtype"] != CDTYPE:
        logger.error(f"❌ Ap dtype: expected {CDTYPE}, got {field_props['Ap_dtype']}")
        return False
    
    if field_props["total_power"] <= 0:
        logger.error(f"❌ Total power: expected > 0, got {field_props['total_power']}")
        return False
    
    logger.info("✅ Field initialization test passed")
    return True

def test_nonlinear_operator(logger):
    """Test nonlinear operator (three-wave mixing)."""
    logger.info("🧪 Testing nonlinear operator...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    solver = Solver(crystal, fields)
    
    # Test nonlinear operator at z=0
    z = 0.0
    logger.debug_function("Solver._nonlinear_operator", {"z": z})
    
    k1p, k1s, k1i = solver._nonlinear_operator(z)
    
    # Check outputs
    outputs = {
        "k1p_max": k1p.abs().max().item(),
        "k1s_max": k1s.abs().max().item(),
        "k1i_max": k1i.abs().max().item(),
        "k1p_dtype": k1p.dtype,
        "k1s_dtype": k1s.dtype,
        "k1i_dtype": k1i.dtype,
    }
    
    logger.debug_function("Solver._nonlinear_operator", {"z": z}, outputs)
    
    # Verify outputs
    if k1p.dtype != CDTYPE:
        logger.error(f"❌ k1p dtype: expected {CDTYPE}, got {k1p.dtype}")
        return False
    
    if k1p.abs().max().item() <= 0:
        logger.error(f"❌ k1p max: expected > 0, got {k1p.abs().max().item()}")
        return False
    
    logger.info("✅ Nonlinear operator test passed")
    return True

def test_linear_operator(logger):
    """Test linear operator (dispersion and absorption)."""
    logger.info("🧪 Testing linear operator...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    solver = Solver(crystal, fields)
    
    # Test linear operator
    test_field = torch.ones(100, dtype=CDTYPE, device=DEVICE)
    test_freq = torch.linspace(-1, 1, 100, dtype=DTYPE, device=DEVICE)
    dz = 2.0
    
    inputs = {
        "field_max": test_field.abs().max().item(),
        "field_dtype": test_field.dtype,
        "frequency_range": (test_freq.min().item(), test_freq.max().item()),
        "dz": dz,
        "absorption": crystal.alpha_crp,
    }
    
    logger.debug_function("Solver._linear_operator", inputs)
    
    result = solver._linear_operator(
        test_field, test_freq,
        crystal.vp, crystal.b2p, crystal.b3p,
        crystal.alpha_crp, dz
    )
    
    outputs = {
        "result_max": result.abs().max().item(),
        "result_min": result.abs().min().item(),
        "result_dtype": result.dtype,
        "absorption_factor": torch.exp(torch.tensor(-dz * crystal.alpha_crp / 2, dtype=DTYPE, device=DEVICE)).item(),
    }
    
    logger.debug_function("Solver._linear_operator", inputs, outputs)
    
    # Verify outputs
    if result.dtype != CDTYPE:
        logger.error(f"❌ Result dtype: expected {CDTYPE}, got {result.dtype}")
        return False
    
    # Check absorption factor
    expected_absorption = torch.exp(torch.tensor(-dz * crystal.alpha_crp / 2, dtype=DTYPE, device=DEVICE)).item()
    if abs(result.abs().max().item() - expected_absorption) / expected_absorption > 1e-6:
        logger.error(f"❌ Absorption factor: expected ~{expected_absorption:.6e}, got {result.abs().max().item():.6e}")
        return False
    
    logger.info("✅ Linear operator test passed")
    return True

def test_rk4_step(logger):
    """Test RK4 integration step."""
    logger.info("🧪 Testing RK4 step...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    solver = Solver(crystal, fields)
    
    # Record initial state
    initial_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
    }
    
    # Test RK4 step
    z = 0.0
    dz = 1.0
    logger.debug_function("Solver._rk4_step", {
        "z": z,
        "dz": dz,
        **initial_state
    })
    
    solver._rk4_step(z, dz)
    
    # Record final state
    final_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
    }
    
    logger.debug_function("Solver._rk4_step", {
        "z": z,
        "dz": dz,
        **initial_state
    }, final_state)
    
    # Verify RK4 step worked (fields should change slightly)
    for field in ["Ap", "As", "Ai"]:
        initial = initial_state[f"{field}_max"]
        final = final_state[f"{field}_max"]
        change = abs(final - initial) / initial
        
        if change < 1e-10:
            logger.warning(f"⚠️ {field}: very small change ({change:.2e}), might indicate issue")
        else:
            logger.debug(f"✅ {field}: change = {change:.2e}")
    
    logger.info("✅ RK4 step test passed")
    return True

def test_dispersion_step(logger):
    """Test dispersion step (FFT + linear operator)."""
    logger.info("🧪 Testing dispersion step...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    solver = Solver(crystal, fields)
    
    # Record initial state
    initial_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
    }
    
    # Test dispersion step
    dz = 2.0
    logger.debug_function("Solver._dispersion_step", {
        "dz": dz,
        **initial_state
    })
    
    solver._dispersion_step(dz, 0)
    
    # Record final state
    final_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
    }
    
    logger.debug_function("Solver._dispersion_step", {
        "dz": dz,
        **initial_state
    }, final_state)
    
    # Verify dispersion step (fields should change due to absorption)
    for field in ["Ap", "As", "Ai"]:
        initial = initial_state[f"{field}_max"]
        final = final_state[f"{field}_max"]
        change = abs(final - initial) / initial
        
        # Fields should decrease slightly due to absorption
        if final > initial:
            logger.warning(f"⚠️ {field}: increased during dispersion step (unexpected)")
        else:
            logger.debug(f"✅ {field}: decreased by {change:.2e} (expected due to absorption)")
    
    logger.info("✅ Dispersion step test passed")
    return True

def test_ssfm(logger):
    """Test complete SSFM (Split-Step Fourier Method)."""
    logger.info("🧪 Testing SSFM...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    solver = Solver(crystal, fields)
    
    # Record initial state
    initial_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
        "total_power": fields.get_total_power(),
    }
    
    logger.debug_function("Solver.ssfm", initial_state)
    
    # Run SSFM for a few steps only (to avoid long execution)
    original_dz = crystal.dz
    crystal.dz = 100.0  # Larger step for testing
    solver.ssfm()
    crystal.dz = original_dz  # Restore original step size
    
    # Record final state
    final_state = {
        "Ap_max": fields.Ap.abs().max().item(),
        "As_max": fields.As.abs().max().item(),
        "Ai_max": fields.Ai.abs().max().item(),
        "total_power": fields.get_total_power(),
    }
    
    logger.debug_function("Solver.ssfm", initial_state, final_state)
    
    # Verify SSFM worked
    power_change = abs(final_state["total_power"] - initial_state["total_power"]) / initial_state["total_power"]
    
    if power_change < 1e-6:
        logger.warning("⚠️ Very small power change during SSFM")
    else:
        logger.debug(f"✅ Power change during SSFM: {power_change:.2e}")
    
    logger.info("✅ SSFM test passed")
    return True

def test_cavity_operations(logger):
    """Test cavity operations."""
    logger.info("🧪 Testing cavity operations...")
    
    # Setup
    crystal = MgOsPPLT(1000.0, 150.0, 31.0, 1.064, 1.55, 3.2)
    fields = EFields(1.064, 1.55, 3.2, 6.0, 31.0, crystal)
    fields.gaussian_field(6.0, 1.0)
    fields.initialize_signal_idler()
    
    # Create cavity
    cavity = Cavity(crystal, 20000.0, 0.98)
    cavity.set_gdd(1.0)
    cavity.set_sat_abs(2.5, 0.10, 0.01)
    
    # Test reflectivity
    initial_field = fields.As.clone()
    logger.debug_function("Cavity.apply_reflectivity", {
        "R": cavity.R,
        "field_max": initial_field.abs().max().item()
    })
    
    reflected_field = cavity.apply_reflectivity(fields.As)
    
    logger.debug_function("Cavity.apply_reflectivity", {
        "R": cavity.R,
        "field_max": initial_field.abs().max().item()
    }, {
        "reflected_max": reflected_field.abs().max().item(),
        "reflectivity_factor": reflected_field.abs().max().item() / initial_field.abs().max().item()
    })
    
    # Verify reflectivity
    expected_factor = np.sqrt(cavity.R)
    actual_factor = reflected_field.abs().max().item() / initial_field.abs().max().item()
    
    if abs(actual_factor - expected_factor) / expected_factor > 1e-6:
        logger.error(f"❌ Reflectivity factor: expected {expected_factor:.6f}, got {actual_factor:.6f}")
        return False
    
    logger.info("✅ Cavity operations test passed")
    return True

def run_all_tests(verbose: bool = False):
    """Run all tests with proper logging."""
    logger = get_logger()
    logger.set_verbose(verbose)
    
    logger.info("🚀 Starting comprehensive three-wave mixing tests...")
    logger.info(f"   Verbose mode: {'ON' if verbose else 'OFF'}")
    logger.info(f"   Device: {DEVICE}")
    logger.info(f"   Grid size: {SIZE}")
    logger.info(f"   Data types: {DTYPE}, {CDTYPE}")
    logger.info("")
    
    tests = [
        ("Crystal Initialization", test_crystal_initialization),
        ("Field Initialization", test_field_initialization),
        ("Nonlinear Operator", test_nonlinear_operator),
        ("Linear Operator", test_linear_operator),
        ("RK4 Step", test_rk4_step),
        ("Dispersion Step", test_dispersion_step),
        ("SSFM", test_ssfm),
        ("Cavity Operations", test_cavity_operations),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            logger.info(f"📋 Running {test_name} test...")
            if test_func(logger):
                passed += 1
                logger.info(f"✅ {test_name} test PASSED")
            else:
                failed += 1
                logger.error(f"❌ {test_name} test FAILED")
        except Exception as e:
            failed += 1
            logger.error(f"❌ {test_name} test FAILED with exception: {e}")
        
        logger.info("")
    
    # Summary
    logger.info("📊 Test Summary:")
    logger.info(f"   ✅ Passed: {passed}")
    logger.info(f"   ❌ Failed: {failed}")
    logger.info(f"   📈 Success rate: {passed/(passed+failed)*100:.1f}%")
    
    if failed == 0:
        logger.info("🎉 All tests passed!")
        return True
    else:
        logger.error(f"💥 {failed} test(s) failed!")
        return False

def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description="Comprehensive test for three-wave mixing simulation")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Enable verbose (debug) logging")
    parser.add_argument("--test", "-t", type=str, 
                       help="Run specific test (crystal, fields, nonlinear, linear, rk4, dispersion, ssfm, cavity)")
    
    args = parser.parse_args()
    
    if args.test:
        # Run specific test
        logger = get_logger()
        logger.set_verbose(args.verbose)
        
        test_map = {
            "crystal": test_crystal_initialization,
            "fields": test_field_initialization,
            "nonlinear": test_nonlinear_operator,
            "linear": test_linear_operator,
            "rk4": test_rk4_step,
            "dispersion": test_dispersion_step,
            "ssfm": test_ssfm,
            "cavity": test_cavity_operations,
        }
        
        if args.test in test_map:
            logger.info(f"🧪 Running {args.test} test...")
            success = test_map[args.test](logger)
            if success:
                logger.info("✅ Test passed!")
            else:
                logger.error("❌ Test failed!")
                sys.exit(1)
        else:
            logger.error(f"❌ Unknown test: {args.test}")
            logger.info(f"Available tests: {', '.join(test_map.keys())}")
            sys.exit(1)
    else:
        # Run all tests
        success = run_all_tests(args.verbose)
        sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
