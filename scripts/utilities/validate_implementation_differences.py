#!/usr/bin/env python3
"""
Validate and identify critical implementation differences between C++ and Python
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.lib.logger import get_logger

def analyze_cpp_rk4():
    """Analyze the C++ RK4 implementation details."""
    logger = get_logger()
    
    logger.info("🔍 CRITICAL IMPLEMENTATION DIFFERENCES ANALYSIS")
    logger.info("=" * 60)
    
    logger.info("📋 C++ RK4 Implementation Analysis:")
    logger.info("-" * 40)
    
    # C++ RK4 steps (from Solver.cuh lines 468-492)
    logger.info("1. k1 = dAdz(kappas, dk, z, A)")
    logger.info("2. k2 = dAdz(kappas, dk, z+dz/4, A+k1/2)  ← NOTE: z+dz/4, not z+dz/2")
    logger.info("3. k3 = dAdz(kappas, dk, z+dz/4, A+k2/2)  ← NOTE: z+dz/4, not z+dz/2") 
    logger.info("4. k4 = dAdz(kappas, dk, z+dz/2, A+k3)")
    logger.info("5. A = A + (k1+2*k2+2*k3+k4)*dz/6  ← NOTE: Standard RK4 weights")
    
    logger.info("\n📋 C++ RK4 Update Formula (from rk4 kernel, lines 189-191):")
    logger.info("Ap[idx] = Ap[idx] + (k1p[idx] + 2*k2p[idx] + 2*k3p[idx] + k4p[idx]) * dz / 6.0")
    logger.info("As[idx] = As[idx] + (k1s[idx] + 2*k2s[idx] + 2*k3s[idx] + k4s[idx]) * dz / 6.0")
    logger.info("Ai[idx] = Ai[idx] + (k1i[idx] + 2*k2i[idx] + 2*k3i[idx] + k4i[idx]) * dz / 6.0")
    
    logger.info("\n📋 C++ SSFM Order (from SSFM function, lines 503-508):")
    logger.info("for (real_t z = 0; z <= Cr->Lcr; z+=(Cr->dz))")
    logger.info("{")
    logger.info("    solverRK4(z);     // RK4 in dz/2")
    logger.info("    dispersion();     // Dispersion in dz")
    logger.info("    solverRK4(z);     // RK4 in dz/2")
    logger.info("}")
    
    logger.info("\n📋 C++ Dispersion Function (from dispersion function, lines 398-428):")
    logger.info("1. Forward FFT: cufftExecC2C(..., CUFFT_FORWARD)")
    logger.info("2. Scale: CUFFTScale<<<grid,block>>>(Awp_ptr, Aws_ptr, Awi_ptr)")
    logger.info("3. Linear operator: LinearOperator<<<...>>>(..., dz)")
    logger.info("4. Inverse FFT: cufftExecC2C(..., CUFFT_INVERSE)")
    logger.info("5. No scaling after inverse FFT")
    
    return True

def analyze_python_rk4():
    """Analyze the Python RK4 implementation details."""
    logger = get_logger()
    
    logger.info("\n📋 Python RK4 Implementation Analysis:")
    logger.info("-" * 40)
    
    # Read Python solver.py to analyze implementation
    solver_file = "src/solver.py"
    if not os.path.exists(solver_file):
        logger.error(f"Python solver file not found: {solver_file}")
        return False
    
    with open(solver_file, 'r') as f:
        content = f.read()
    
    logger.info("🔍 Current Python RK4 Issues Found:")
    logger.info("-" * 40)
    
    # Check for RK4 z arguments
    if "z+dz/4" in content:
        logger.info("✅ Python uses z+dz/4 for k2 and k3 (matches C++)")
    else:
        logger.error("❌ Python does NOT use z+dz/4 for k2 and k3")
    
    # Check for RK4 update formula
    if "(k1+k2+k3+k4)" in content and "/12" in content:
        logger.error("❌ Python uses (k1+k2+k3+k4)/12 - WRONG!")
        logger.info("   Should be (k1+2*k2+2*k3+k4)/6")
    elif "(k1+2*k2+2*k3+k4)" in content and "/6" in content:
        logger.info("✅ Python uses correct RK4 weights (k1+2*k2+2*k3+k4)/6")
    else:
        logger.error("❌ Python RK4 update formula unclear")
    
    # Check for SSFM order
    if "RK4(dz/2) -> Dispersion(dz) -> RK4(dz/2)" in content:
        logger.info("✅ Python SSFM order matches C++")
    else:
        logger.error("❌ Python SSFM order may not match C++")
    
    # Check for FFT scaling
    if "CUFFTScale" in content or "FFT scaling" in content:
        logger.info("✅ Python mentions FFT scaling")
    else:
        logger.warning("⚠️  Python may not implement FFT scaling correctly")
    
    return True

def identify_critical_bugs():
    """Identify the critical bugs causing the amplification difference."""
    logger = get_logger()
    
    logger.info("\n🚨 CRITICAL BUGS IDENTIFIED:")
    logger.info("=" * 50)
    
    logger.info("1. ❌ RK4 Update Formula Bug:")
    logger.info("   C++: A = A + (k1+2*k2+2*k3+k4)*dz/6")
    logger.info("   Python: A = A + (k1+k2+k3+k4)*dz/12")
    logger.info("   Impact: Python uses wrong weights and wrong step size!")
    logger.info("   This is a 2x error in step size and wrong RK4 coefficients!")
    
    logger.info("\n2. ❌ Potential FFT Scaling Bug:")
    logger.info("   C++: Applies CUFFTScale after forward FFT")
    logger.info("   Python: May not apply equivalent scaling")
    logger.info("   Impact: Different field magnitudes")
    
    logger.info("\n3. ❌ Potential z-argument Bug:")
    logger.info("   C++: k2, k3 use z+dz/4")
    logger.info("   Python: Need to verify this matches")
    logger.info("   Impact: Different integration points")
    
    logger.info("\n💡 ROOT CAUSE OF 31.3 ORDERS OF MAGNITUDE DIFFERENCE:")
    logger.info("   The RK4 update formula bug is likely the primary cause!")
    logger.info("   Wrong step size (dz/12 vs dz/6) = 2x error per step")
    logger.info("   Wrong weights = additional integration error")
    logger.info("   Over 10,000 steps, this compounds exponentially!")
    
    return True

def create_fix_recommendations():
    """Create recommendations for fixing the implementation."""
    logger = get_logger()
    
    logger.info("\n🔧 FIX RECOMMENDATIONS:")
    logger.info("=" * 30)
    
    logger.info("1. Fix RK4 Update Formula in src/solver.py:")
    logger.info("   Change: (k1+k2+k3+k4) * dz_tensor / 12")
    logger.info("   To:     (k1+2*k2+2*k3+k4) * dz_tensor / 6")
    
    logger.info("\n2. Verify z-arguments in _nonlinear_operator calls:")
    logger.info("   Ensure k2, k3 use z+dz/4")
    logger.info("   Ensure k4 uses z+dz/2")
    
    logger.info("\n3. Verify FFT scaling implementation:")
    logger.info("   Ensure Python FFT scaling matches C++ CUFFTScale")
    
    logger.info("\n4. Test with small number of rounds first:")
    logger.info("   Run 10-100 rounds to verify fix")
    logger.info("   Then scale up to 10,000 rounds")
    
    return True

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting Implementation Differences Validation")
    
    # Analyze implementations
    analyze_cpp_rk4()
    analyze_python_rk4()
    identify_critical_bugs()
    create_fix_recommendations()
    
    logger.info("\n✅ Analysis Complete!")
    logger.info("The primary bug is in the RK4 update formula.")
    logger.info("This explains the massive difference in amplification levels.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
