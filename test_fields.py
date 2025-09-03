#!/usr/bin/env python3
"""Test field initialization step by step."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("🔍 Testing field initialization...")

try:
    from src.simulator import OPOSimulator
    print("✅ Imported OPOSimulator")
    
    # Create simulator
    simulator = OPOSimulator(crystal_type="MgOsPPLT")
    print("✅ Created simulator")
    
    # Setup crystal
    crystal = simulator.setup_crystal(
        Lcr=1000.0,  # 1mm crystal
        T=150.0,  # 150°C
        Lambda=31.0,  # 31μm period
        lp=1.064,  # 1064nm pump
        ls=1.55,   # 1550nm signal
        li=3.2     # 3200nm idler
    )
    print("✅ Setup crystal")
    
    # Setup fields
    print("🔍 About to setup fields...")
    fields = simulator.setup_fields(power=6.0, waist=31.0)
    print("✅ Setup fields")
    
    # Initialize fields
    print("🔍 About to initialize gaussian fields...")
    fields.gaussian_field(power=6.0, fwhm=1.0)
    print("✅ Initialized gaussian fields")
    
    print("🔍 About to initialize signal/idler...")
    fields.initialize_signal_idler()
    print("✅ Initialized signal/idler")
    
    print("✅ All field initialization completed successfully!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
