#!/usr/bin/env python3
"""
Three-Wave Mixing OPO Simulation - MPS Optimized

This main application is specifically optimized for Apple MPS, utilizing Metal Performance Shaders (MPS)
for GPU acceleration and memory optimization.
"""

import torch
import torch.mps
import time
import psutil
import gc
import argparse
from typing import Dict, Any, Optional
import sys
import os
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.simulator import OPOSimulator
from src.crystals import MgOsPPLT
from src.lib.constants import *
from src.lib.utils import timing_context, MemoryManager, ProgressTracker, get_progress_tracker, validate_simulation_state


class MPSOptimizer:
    """MPS specific optimizations for maximum performance."""
    
    def __init__(self):
        self.device = self._setup_mps_device()
        self.memory_manager = MemoryManager()
        self._configure_torch_optimizations()
        self.output_dir = self._setup_output_directory()
    
    def _setup_mps_device(self) -> torch.device:
        """Setup MPS device with MPS optimizations."""
        if torch.backends.mps.is_available():
            device = torch.device('mps')
            print(f"✅ MPS GPU acceleration enabled on MPS")
            
            # Enable MPS optimizations
            torch.backends.mps.enable_fallback_to_cpu = False
            torch.backends.mps.is_built = True
            
            # Set memory fraction for MPS (36GB unified memory)
            # Use 80% to leave room for system and other processes
            torch.mps.set_per_process_memory_fraction(0.8)
            
            return device
        else:
            print("⚠️  MPS not available, falling back to CPU")
            return torch.device('cpu')
    
    def _setup_output_directory(self) -> str:
        """Setup output directory for MPS simulations."""
        output_dir = "output/mps"
        
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Create subdirectories for different data types
        os.makedirs(os.path.join(output_dir, "fields"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "crystals"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "cavity"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "simulation"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        
        print(f"📁 MPS output directory: {output_dir}")
        return output_dir
    
    def get_output_path(self, category: str, filename: str) -> str:
        """Get full output path for a specific category and filename."""
        return os.path.join(self.output_dir, category, filename)
    
    def save_simulation_data(self, data: Dict[str, Any], filename: str) -> str:
        """Save simulation data to MPS output directory."""
        import json
        from datetime import datetime
        
        # Add metadata
        data['metadata'] = {
            'platform': 'MPS',
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'memory_info': self.get_memory_info()
        }
        
        # Save to simulation directory
        output_path = self.get_output_path('simulation', filename)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"💾 Simulation data saved: {output_path}")
        return output_path
    
    def _configure_torch_optimizations(self):
        """Configure PyTorch for optimal MPS performance."""
        # Enable optimizations
        torch.backends.mps.enable_fallback_to_cpu = False
        
        # Memory optimizations
        torch.backends.mps.enable_memory_efficient_sdp = True
        
        # Set default tensor type for MPS
        if self.device.type == 'mps':
            torch.set_default_tensor_type('torch.FloatTensor')
    
    def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory information for MPS."""
        if self.device.type == 'mps':
            # For MPS, we'll use system memory info since MPS doesn't expose GPU memory directly
            memory = psutil.virtual_memory()
            return {
                'device': 'MPS',
                'total_gb': memory.total / (1024**3),
                'available_gb': memory.available / (1024**3),
                'used_gb': memory.used / (1024**3),
                'utilization_percent': memory.percent,
                'unified_memory': True
            }
        else:
            return {
                'device': 'CPU',
                'total_gb': psutil.virtual_memory().total / (1024**3),
                'available_gb': psutil.virtual_memory().available / (1024**3),
                'used_gb': psutil.virtual_memory().used / (1024**3),
                'utilization_percent': psutil.virtual_memory().percent,
                'unified_memory': False
            }
    
    def optimize_memory(self):
        """Optimize memory usage for MPS."""
        if self.device.type == 'mps':
            # Clear MPS memory cache
            torch.mps.empty_cache()
        
        # Clear Python memory
        gc.collect()
        
        # Clear PyTorch cache
        if hasattr(torch, 'mps') and torch.mps.is_available():
            torch.mps.empty_cache()


class MPSOPOSimulator(OPOSimulator):
    """OPO Simulator optimized for MPS."""
    
    def __init__(self, crystal_type: str = "MgOsPPLT"):
        super().__init__(crystal_type)
        self.mps_optimizer = MPSOptimizer()
        self.device = self.mps_optimizer.device
        
        # Override device in constants for MPS
        global DEVICE
        DEVICE = self.device
        
        print(f"🚀 MPS Optimized OPO Simulator initialized on MPS")
        print(f"   Device: {self.device}")
        print(f"   Crystal: {crystal_type}")
    
    def setup_crystal(self, **kwargs) -> MgOsPPLT:
        """Setup crystal with MPS optimizations."""
        print(f"\n🔬 Setting up {self.crystal_type} crystal for MPS...")
        
        # Use optimized parameters for MPS
        crystal_params = {
            'Lcr': kwargs.get('Lcr', 5000.0),  # 5mm crystal
            'T': kwargs.get('T', 57.0),        # Optimal temperature
            'Lambda': kwargs.get('Lambda', 7.97),  # QPM period
            'lp': kwargs.get('lp', 0.532),     # Green pump
            'ls': kwargs.get('ls', 1.064),     # Near-IR signal
            'li': kwargs.get('li', 1.064),     # Near-IR idler
        }
        
        crystal = MgOsPPLT(**crystal_params)
        
        # Move crystal tensors to MPS if available
        if self.device.type == 'mps':
            for attr in dir(crystal):
                if attr.startswith('_') or callable(getattr(crystal, attr)):
                    continue
                value = getattr(crystal, attr)
                if isinstance(value, torch.Tensor):
                    setattr(crystal, attr, value.to(self.device))
        
        print(f"✅ Crystal setup completed for MPS")
        return crystal
    
    def setup_fields(self, power: float, waist: float, **kwargs) -> Any:
        """Setup fields with MPS memory optimization."""
        print(f"\n⚡ Setting up electric fields for MPS...")
        
        # Use optimized field parameters
        field_params = {
            'power': power,
            'waist': waist,
            'field_type': kwargs.get('field_type', 'gaussian'),
            'fwhm': kwargs.get('fwhm', 1.0),  # 1ps FWHM for MPS
        }
        
        fields = super().setup_fields(**field_params)
        
        # Optimize memory usage
        self.mps_optimizer.optimize_memory()
        
        print(f"✅ Fields setup completed for MPS")
        return fields
    
    def run_optimized_simulation(self, 
                                num_round_trips: int = 1000,
                                save_interval: int = 100) -> Dict[str, Any]:
        """Run optimized simulation for MPS."""
        print(f"\n🚀 Running MPS optimized simulation...")
        print(f"   Round trips: {num_round_trips}")
        print(f"   Save interval: {save_interval}")
        
        # Memory optimization before simulation
        self.mps_optimizer.optimize_memory()
        
        # Ensure solver is set up
        if self.solver is None:
            print("Setting up solver...")
            self.setup_solver()
        
        # Create tqdm progress bar for MPS simulation
        progress_bar = tqdm(
            total=num_round_trips,
            desc="🚀 ",
            unit="rounds",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ncols=100,
            colour='green'
        )
        
        start_time = time.time()
        
        try:
            # Override the solver's run_opo method to use our progress bar
            original_run_opo = self.solver.run_opo
            
            def run_opo_with_progress(save_round_trips=None):
                """Custom run_opo method with tqdm progress bar."""
                if save_round_trips is None:
                    save_round_trips = []
                
                # Initialize progress tracking
                progress = get_progress_tracker(num_round_trips, "OPO simulation")
                
                with timing_context("OPO simulation"):
                    for round_trip in tqdm(range(num_round_trips), desc="OPO simulation"):
                        # Run SSFM through crystal
                        self.solver.ssfm()
                        
                        # Apply intracavity elements
                        if self.cavity:
                            self.solver._apply_intracavity_elements()
                            
                            # Apply boundary conditions for resonant fields
                            if self.fields.res_fields[1]:  # Signal resonant
                                self.fields.As = self.cavity.apply_reflectivity(self.fields.As)
                            if self.fields.res_fields[2]:  # Idler resonant
                                self.fields.Ai = self.cavity.apply_reflectivity(self.fields.Ai)
                            
                            # Repump with continuous wave
                            self.fields.cw_field(self.fields.power)
                        
                        # Save data at specified round trips
                        if round_trip in save_round_trips:
                            self.solver._save_round_trip_data(round_trip, self.mps_optimizer.output_dir)
                        
                        # Validate simulation state
                        if round_trip % (num_round_trips // 10) == 0:
                            if not validate_simulation_state(
                                self.fields.Ap, self.fields.As, self.fields.Ai, round_trip
                            ):
                                print(f"Simulation failed at round trip {round_trip}")
                                break
                        
                        # Update tqdm progress bar
                        progress_bar.update(1)
                        
                        # Update internal progress tracker
                        progress.update()
            
            # Temporarily replace the method
            self.solver.run_opo = run_opo_with_progress
            
            # Run simulation with tqdm progress tracking
            results = self.run_opo(save_round_trips=list(range(0, num_round_trips, save_interval)))
            
            # Restore original method
            self.solver.run_opo = original_run_opo
            
            # Update progress bar to completion
            progress_bar.n = num_round_trips
            progress_bar.refresh()
            
            end_time = time.time()
            total_time = end_time - start_time
            
            # Add MPS specific metadata
            results['mps_metadata'] = {
                'simulation_time_seconds': total_time,
                'round_trips_per_second': num_round_trips / total_time,
                'device': str(self.device),
                'memory_optimized': True,
                'platform': 'MPS'
            }
            
            # Save results to MPS output directory
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"mps_simulation_{timestamp}.json"
            self.mps_optimizer.save_simulation_data(results, filename)
            
            print(f"\n✅ MPS simulation completed in {total_time:.2f} seconds")
            print(f"   Performance: {num_round_trips/total_time:.1f} round trips/second")
            
            return results
            
        except Exception as e:
            print(f"❌ Simulation failed: {e}")
            return {'error': str(e)}
        finally:
            # Close progress bar
            progress_bar.close()
            
            # Cleanup and memory optimization
            self.mps_optimizer.optimize_memory()
    
    def print_mps_summary(self):
        """Print MPS specific simulation summary."""
        print(f"\n" + "="*60)
        print(f"MPS SIMULATION SUMMARY")
        print(f"="*60)
        
        # Crystal info
        if self.crystal:
            print(f"Crystal: {self.crystal_type}")
            print(f"  Length: {self.crystal.Lcr/1000:.1f} mm")
            print(f"  Temperature: {self.crystal.T:.1f} °C")
            print(f"  QPM Period: {self.crystal.Lambda:.3f} μm")
        
        # Cavity info
        if self.cavity:
            print(f"Cavity:")
            print(f"  Length: {self.cavity.Lcav/1000:.1f} mm")
            print(f"  Round-trip time: {self.cavity.trt:.3f} ps")
            print(f"  Free spectral range: {self.cavity.fsr:.3f} THz")
        
        # Field info
        if self.fields:
            print(f"Fields:")
            print(f"  Pump: {self.fields.lp:.3f} μm")
            print(f"  Signal: {self.fields.ls:.3f} μm")
            print(f"  Idler: {self.fields.li:.3f} μm")
            print(f"  Power: {self.fields.power:.1f} W")
            print(f"  Waist: {self.fields.waist:.1f} μm")
        
        # MPS specific info
        memory_info = self.mps_optimizer.get_memory_info()
        print(f"MPS Memory:")
        print(f"  Device: {memory_info['device']}")
        print(f"  Total: {memory_info['total_gb']:.1f} GB")
        print(f"  Available: {memory_info['available_gb']:.1f} GB")
        print(f"  Used: {memory_info['used_gb']:.1f} GB")
        print(f"  Utilization: {memory_info['utilization_percent']:.1f}%")
        
        print(f"="*60)


def main():
    """Main function for MPS optimized OPO simulation."""
    print("🚀" + "="*58 + "🚀")
    print("THREE-WAVE MIXING OPO SIMULATOR - MPS OPTIMIZED")
    print("🚀" + "="*58 + "🚀")
    print("Optimized for Apple MPS")
    print("Utilizing Metal Performance Shaders (MPS) for GPU acceleration")
    print("🚀" + "="*58 + "🚀")
    
    try:
        # Initialize MPS optimized simulator
        print(f"\n1. Initializing MPS Optimized Simulator...")
        simulator = MPSOPOSimulator("MgOsPPLT")
        
        # Setup crystal with MPS optimizations
        print(f"\n2. Setting up MgOsPPLT crystal...")
        crystal = simulator.setup_crystal(
            Lcr=5000.0,    # 5mm crystal
            T=57.0,        # Optimal temperature
            Lambda=7.97,   # QPM period
            lp=0.532,      # Green pump
            ls=1.064,      # Near-IR signal
            li=1.064       # Near-IR idler
        )
        
        # Store crystal in simulator
        simulator.crystal = crystal
        
        # Setup cavity
        print(f"\n3. Setting up optical cavity...")
        cavity = simulator.setup_cavity(
            Lcav=20000.0,         # 20mm cavity
            R=0.98,               # High reflectivity
            gdd_factor=1.0,       # Full GDD compensation
            sat_abs={              # Saturable absorber
                'I_sat': 2.5,
                'mod_depth': 0.1,
                'q_ns': 0.01
            }
        )
        
        # Setup fields with MPS optimization
        print(f"\n4. Setting up electric fields...")
        fields = simulator.setup_fields(
            power=10.0,        # 10W input power
            waist=25.0,        # 25μm beam waist
            field_type='gaussian',
            fwhm=1.0           # 1ps FWHM
        )
        
        # Print MPS summary
        simulator.print_mps_summary()
        
        # Run optimized simulation
        print(f"\n5. Running MPS optimized simulation...")
        results = simulator.run_optimized_simulation(
            num_round_trips=1000,
            save_interval=100
        )
        
        if 'error' not in results:
            print(f"\n🎉 MPS simulation completed successfully!")
            print(f"Results: {len(results)} data points collected")
        else:
            print(f"\n❌ Simulation failed: {results['error']}")
        
        # Cleanup
        print(f"\n6. Cleaning up MPS resources...")
        simulator.cleanup()
        simulator.mps_optimizer.optimize_memory()
        
        print(f"\n✅ MPS simulation completed!")
        
    except Exception as e:
        print(f"\n❌ MPS simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    # Show help if no arguments provided
    if len(sys.argv) == 1:
        print("🚀 MPS Optimized OPO Simulation")
        print("Usage: python main-mps.py [OPTIONS]")
        print("\nOptions:")
        print("  --rounds N           Number of round trips (default: 1000)")
        print("  --power P            Input power in watts (default: 10.0)")
        print("  --waist W            Beam waist in micrometers (default: 25.0)")
        print("  --fwhm F             Pulse FWHM in picoseconds (default: 1.0)")
        print("  --monitor-memory     Enable memory monitoring")
        print("  --save-interval I    Data save interval (default: 100)")
        print("  --help               Show this help message")
        print("\nExamples:")
        print("  python main-mps.py --rounds 2000 --power 20")
        print("  python main-mps.py --monitor-memory --rounds 500")
        print("  python main-mps.py --waist 30 --fwhm 2.0")
        print("\nPress Enter to continue with default settings, or Ctrl+C to exit...")
        try:
            input()
        except KeyboardInterrupt:
            print("\nExiting...")
            sys.exit(0)
    
    sys.exit(main())
