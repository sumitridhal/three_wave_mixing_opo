#!/usr/bin/env python3
"""
Simple test runner for the OPO simulation tests.

This script provides an easy way to run tests without pytest.
"""

import sys
import os
import importlib.util

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def run_test_module(module_name):
    """Run a test module and return success status."""
    try:
        # Import the test module
        spec = importlib.util.spec_from_file_location(
            module_name, 
            os.path.join(__file__, '..', f'{module_name}.py')
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Run the test function if it exists
        if hasattr(module, 'run_basic_tests'):
            module.run_basic_tests()
            return True
        else:
            print(f"❌ Module {module_name} has no run_basic_tests function")
            return False
            
    except Exception as e:
        print(f"❌ Failed to run {module_name}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test runner function."""
    print("=" * 60)
    print("OPO SIMULATION TEST RUNNER")
    print("=" * 60)
    
    # List of test modules to run
    test_modules = [
        'test_core'
    ]
    
    passed = 0
    total = len(test_modules)
    
    for module_name in test_modules:
        print(f"\nRunning {module_name}...")
        if run_test_module(module_name):
            passed += 1
            print(f"✅ {module_name} passed")
        else:
            print(f"❌ {module_name} failed")
    
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} modules passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
