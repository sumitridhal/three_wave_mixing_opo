#!/usr/bin/env python3
"""
Test the RK4 fix with a small number of rounds to verify it works
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.lib.logger import get_logger
from src.simulator import OPOSimulator

def test_rk4_fix():
    """Test the RK4 fix with 10 rounds."""
    logger = get_logger()
    
    logger.info("🧪 Testing RK4 Fix with 10 Rounds")
    logger.info("=" * 50)
    
    # Create simulator
    simulator = OPOSimulator()
    
    # Setup components with C++ parameters
    simulator.setup_crystal(5000.0, 57.0, 7.97, 0.532, 1.064, 1.064)
    simulator.setup_fields(power=6.0, waist=31.0)
    simulator.setup_solver()
    simulator.setup_cavity(Lcav=20000.0, R=0.98)
    # Add GDD compensation and saturable absorber like C++
    simulator.cavity.set_gdd(1.0)
    simulator.cavity.set_sat_abs(I_sat=2.5, mod_depth=0.10, q_ns=0.01)
    
    # Get initial field values
    initial_signal_max = simulator.fields.As.abs().max().item()
    initial_pump_max = simulator.fields.Ap.abs().max().item()
    
    logger.info(f"Initial signal max: {initial_signal_max:.6e}")
    logger.info(f"Initial pump max: {initial_pump_max:.6e}")
    
    # Run 10 rounds
    logger.info("Running 10 rounds...")
    simulator.solver.run_opo(num_round_trips=10)
    
    # Get final field values
    final_signal_max = simulator.fields.As.abs().max().item()
    final_pump_max = simulator.fields.Ap.abs().max().item()
    
    logger.info(f"Final signal max: {final_signal_max:.6e}")
    logger.info(f"Final pump max: {final_pump_max:.6e}")
    
    # Calculate amplification
    signal_amplification = final_signal_max / initial_signal_max
    pump_change = final_pump_max / initial_pump_max
    
    logger.info(f"Signal amplification: {signal_amplification:.6e}")
    logger.info(f"Pump change: {pump_change:.6e}")
    
    # Check if we're getting reasonable amplification
    if signal_amplification > 1.0:
        logger.info("✅ Signal is amplifying - RK4 fix appears to be working!")
    else:
        logger.warning("⚠️  Signal is not amplifying - may need further investigation")
    
    if signal_amplification > 1e6:
        logger.info("🚀 Strong amplification detected - this looks promising!")
    elif signal_amplification > 1e3:
        logger.info("📈 Moderate amplification detected")
    elif signal_amplification > 1e1:
        logger.info("📊 Weak amplification detected")
    
    return signal_amplification

def test_100_rounds():
    """Test with 100 rounds to see amplification trend."""
    logger = get_logger()
    
    logger.info("\n🧪 Testing RK4 Fix with 100 Rounds")
    logger.info("=" * 50)
    
    # Create simulator
    simulator = OPOSimulator()
    
    # Setup components with C++ parameters
    simulator.setup_crystal(5000.0, 57.0, 7.97, 0.532, 1.064, 1.064)
    simulator.setup_fields(power=6.0, waist=31.0)
    simulator.setup_solver()
    simulator.setup_cavity(Lcav=20000.0, R=0.98)
    # Add GDD compensation and saturable absorber like C++
    simulator.cavity.set_gdd(1.0)
    simulator.cavity.set_sat_abs(I_sat=2.5, mod_depth=0.10, q_ns=0.01)
    
    # Get initial field values
    initial_signal_max = simulator.fields.As.abs().max().item()
    
    logger.info(f"Initial signal max: {initial_signal_max:.6e}")
    
    # Run 100 rounds
    logger.info("Running 100 rounds...")
    simulator.solver.run_opo(num_round_trips=100)
    
    # Get final field values
    final_signal_max = simulator.fields.As.abs().max().item()
    
    logger.info(f"Final signal max: {final_signal_max:.6e}")
    
    # Calculate amplification
    signal_amplification = final_signal_max / initial_signal_max
    
    logger.info(f"Signal amplification: {signal_amplification:.6e}")
    
    # Check if we're getting reasonable amplification
    if signal_amplification > 1e10:
        logger.info("🚀 Very strong amplification - RK4 fix is working!")
    elif signal_amplification > 1e6:
        logger.info("📈 Strong amplification detected")
    elif signal_amplification > 1e3:
        logger.info("📊 Moderate amplification detected")
    elif signal_amplification > 1e1:
        logger.info("📈 Weak amplification detected")
    else:
        logger.warning("⚠️  Still not getting strong amplification")
    
    return signal_amplification

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Testing RK4 Implementation Fix")
    logger.info("This should show much better amplification than before!")
    
    # Test with 10 rounds first
    amp_10 = test_rk4_fix()
    
    # Test with 100 rounds
    amp_100 = test_100_rounds()
    
    logger.info("\n📊 SUMMARY:")
    logger.info("=" * 30)
    logger.info(f"10 rounds amplification: {amp_10:.6e}")
    logger.info(f"100 rounds amplification: {amp_100:.6e}")
    
    if amp_100 > 1e6:
        logger.info("✅ RK4 fix appears to be working!")
        logger.info("Ready to test with 10,000 rounds")
    else:
        logger.warning("⚠️  May need further investigation")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
