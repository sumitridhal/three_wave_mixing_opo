#!/usr/bin/env python3
"""Test imports to isolate the hanging issue."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("🔍 Testing imports...")

try:
    print("Importing torch...")
    import torch
    print("✅ torch imported")
    
    print("Importing constants...")
    from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
    print(f"✅ constants imported: SIZE={SIZE}, DTYPE={DTYPE}, CDTYPE={CDTYPE}, DEVICE={DEVICE}")
    
    print("Importing fields...")
    from src.fields import EFields
    print("✅ EFields imported")
    
    print("Importing crystals...")
    from src.crystals import MgOsPPLT
    print("✅ MgOsPPLT imported")
    
    print("Importing simulator...")
    from src.simulator import OPOSimulator
    print("✅ OPOSimulator imported")
    
    print("✅ All imports successful!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
