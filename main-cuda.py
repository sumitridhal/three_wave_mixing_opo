#!/usr/bin/env python3
"""
Example script demonstrating the Three-Wave Mixing OPO Python simulator.

This script shows how to:
1. Setup and configure the OPO simulation
2. Run single pass and full OPO simulations
3. Analyze results and performance
4. Use different crystal types and cavity configurations

Author: Converted from CUDA implementation by Alfredo Daniel Sanchez
"""

import torch
import time
from src.simulator import OPOSimulator

def main():
    """Main example function."""
    print("="*80)
    print("THREE-WAVE MIXING OPO SIMULATOR - PYTHON IMPLEMENTATION")
    print("="*80)
    print("This example demonstrates the Python implementation of the")
    print("Three-Wave Mixing Optical Parametric Oscillator simulation.")
    print("="*80)
    
    # Check device availability
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name()}")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        print("CUDA not available, using CPU")
    
    print(f"PyTorch version: {torch.__version__}")
    print("="*80)
    
    try:
        # Create simulator instance
        print("\n1. Initializing OPO Simulator...")
        simulator = OPOSimulator(crystal_type="MgOsPPLT")
        
        # Setup crystal (MgO:sPPLT)
        print("\n2. Setting up nonlinear crystal...")
        crystal = simulator.setup_crystal(
            Lcr=5000.0,      # 5 mm crystal length
            T=57.0,          # 57°C temperature
            Lambda=7.97,     # 7.97 μm QPM grating period
            lp=0.532,        # 532 nm pump wavelength
            ls=1.064,        # 1064 nm signal wavelength
            li=1.064         # 1064 nm idler wavelength
        )
        
        # Setup optical cavity
        print("\n3. Setting up optical cavity...")
        cavity = simulator.setup_cavity(
            Lcav=20000.0,    # 20 mm cavity length
            R=0.98,          # 98% mirror reflectivity
            gdd_factor=1.0,  # 100% GDD compensation
            sat_abs={        # Saturable absorber (SESAM)
                'I_sat': 2.5,        # Saturation intensity
                'mod_depth': 0.10,   # Modulation depth
                'q_ns': 0.01         # Non-saturable loss
            }
        )
        
        # Setup electric fields with Gaussian pulse
        fields = simulator.setup_fields(
            power=10.0,       # 10 W input power
            waist=25.0,       # 25 μm beam waist
            field_type='gaussian',
            fwhm=1.0          # 1 ps FWHM
        )
        
        # Print simulation summary
        print("\n5. Simulation Configuration Summary:")
        simulator.print_simulation_summary()
        
        # Run quick test
        print("\n6. Running quick test simulation...")
        test_results = simulator.run_quick_test()
        
        print(f"\nQuick test completed!")
        print(f"Final powers:")
        print(f"  Pump: {test_results['final_powers']['pump']:.3e}")
        print(f"  Signal: {test_results['final_powers']['signal']:.3e}")
        print(f"  Idler: {test_results['final_powers']['idler']:.3e}")
        
        # Run full OPO simulation
        print("\n7. Running full OPO simulation...")
        
        # Save data at specific round trips
        save_round_trips = [9990, 9995, 9999]  # Last few round trips
        
        opo_results = simulator.run_opo(save_round_trips=save_round_trips)
        
        print(f"\nOPO simulation completed!")
        print(f"Final powers:")
        print(f"  Pump: {opo_results['final_powers']['pump']:.3e}")
        print(f"  Signal: {opo_results['final_powers']['signal']:.3e}")
        print(f"  Idler: {opo_results['final_powers']['idler']:.3e}")
        print(f"Data saved at round trips: {opo_results['saved_round_trips']}")
        
        # Performance analysis
        print("\n8. Performance Analysis:")
        memory_info = simulator.get_simulation_summary()['memory_info']
        if memory_info['device'] != 'cpu':
            print(f"GPU Memory Usage:")
            print(f"  Allocated: {memory_info['allocated_mb']:.1f} MB")
            print(f"  Reserved: {memory_info['reserved_mb']:.1f} MB")
            print(f"  Peak: {memory_info['peak_mb']:.1f} MB")
            print(f"  Utilization: {memory_info['utilization_percent']:.1f}%")
        
        # Cleanup
        print("\n9. Cleaning up resources...")
        simulator.cleanup()
        
        print("\n" + "="*80)
        print("SIMULATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        
    except Exception as e:
        print(f"\nError during simulation: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Ensure cleanup
        if 'simulator' in locals():
            simulator.cleanup()

def run_custom_simulation():
    """Run a custom simulation with different parameters."""
    print("\n" + "="*60)
    print("CUSTOM SIMULATION EXAMPLE")
    print("="*60)
    
    try:
        # Create simulator
        simulator = OPOSimulator()
        
        # Custom crystal setup
        crystal = simulator.setup_crystal(
            Lcr=3000.0,      # 3 mm crystal
            T=60.0,          # 60°C
            Lambda=8.0,      # 8 μm grating
            lp=0.515,        # 515 nm pump
            ls=1.030,        # 1030 nm signal
            li=1.030         # 1030 nm idler
        )
        
        # Custom cavity
        cavity = simulator.setup_cavity(
            Lcav=15000.0,    # 15 mm cavity
            R=0.95,          # 95% reflectivity
            eom_beta=0.5,    # EOM modulation
            eom_frequency=0.1, # 0.1 THz
            gdd_factor=0.8   # 80% GDD compensation
        )
        
        # Custom fields
        fields = simulator.setup_fields(
            power=10.0,      # 10 W power
            waist=25.0,      # 25 μm waist
            field_type='gaussian',
            fwhm=2.0,        # 2 ps FWHM
            chirp=0.1        # 0.1 ps² chirp
        )
        
        # Run simulation
        results = simulator.run_single_pass()
        
        print(f"\nCustom simulation completed!")
        print(f"Results: {results}")
        
        simulator.cleanup()
        
    except Exception as e:
        print(f"Error in custom simulation: {e}")

if __name__ == "__main__":
    # Run main example
    main()
    
    # Run custom example
    run_custom_simulation()
    
    print("\nAll examples completed!")
