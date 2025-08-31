#!/usr/bin/env python3
"""
Simple test script for the OPO simulation.
"""

def test_basic():
    """Test basic functionality."""
    print("Testing basic functionality...")
    
    try:
        import src
        print("✅ Source package imported successfully")
        
        from src.crystals import MgOsPPLT
        print("✅ MgOsPPLT imported successfully")
        
        # Create a simple crystal instance
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        print("✅ Crystal instance created successfully")
        
        # Test basic crystal properties
        n_pump = crystal.n(0.532, 57.0)
        print(f"✅ Refractive index at 532nm, 57°C: {n_pump:.4f}")
        
        print("\n🎉 All basic tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("SIMPLE OPO SIMULATION TEST")
    print("=" * 60)
    
    success = test_basic()
    
    if success:
        print("\n✅ Basic functionality is working correctly!")
    else:
        print("\n❌ There are issues that need to be fixed.")
    
    print("=" * 60)
