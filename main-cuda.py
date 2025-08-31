#!/usr/bin/env python3
"""
Three-Wave Mixing OPO Simulation - CUDA Optimized

This main application is specifically optimized for NVIDIA GPUs
with CUDA support, utilizing GPU acceleration and memory optimization.
"""

import torch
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


class CudaOptimizer:
    """CUDA specific optimizations for maximum performance."""
    
    def __init__(self):
        self.device = self._setup_cuda_device()
        self.memory_manager = MemoryManager()
        self._configure_torch_optimizations()
        self.output_dir = self._setup_output_directory()
    
    def _setup_cuda_device(self) -> torch.device:
        """Setup CUDA device with optimizations."""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"✅ CUDA GPU acceleration enabled")
            
            # Get GPU information
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"   GPU: {gpu_name}")
            print(f"   Memory: {gpu_memory:.1f} GB")
            
            # Set memory fraction (use 90% of available GPU memory)
            torch.cuda.set_per_process_memory_fraction(0.9)
            
            # Enable CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            return device
        else:
            print("⚠️  CUDA not available, falling back to CPU")
            return torch.device('cpu')
    
    def _setup_output_directory(self) -> str:
        """Setup output directory for CUDA simulations."""
        output_dir = "output/cuda"
        
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Create subdirectories for different data types
        os.makedirs(os.path.join(output_dir, "fields"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "crystals"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "cavity"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "simulation"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        
        print(f"📁 CUDA output directory: {output_dir}")
        return output_dir
    
    def get_output_path(self, category: str, filename: str) -> str:
        """Get full output path for a specific category and filename."""
        return os.path.join(self.output_dir, category, filename)
    
    def save_simulation_data(self, data: Dict[str, Any], filename: str) -> str:
        """Save simulation data to CUDA output directory."""
        import json
        from datetime import datetime
        
        # Add metadata
        data['metadata'] = {
            'platform': 'CUDA (NVIDIA GPU)',
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
            'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0,
            'memory_info': self.get_memory_info()
        }
        
        # Save to simulation directory
        output_path = self.get_output_path('simulation', filename)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"💾 Simulation data saved: {output_path}")
        return output_path
    
    def _configure_torch_optimizations(self):
        """Configure PyTorch for optimal CUDA performance."""
        if self.device.type == 'cuda':
            # Enable CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Set default tensor type for CUDA
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
    
    def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory information for CUDA GPU."""
        if self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            utilization = (allocated / total) * 100 if total > 0 else 0
            
            return {
                'device': 'CUDA GPU',
                'total_gb': total,
                'allocated_gb': allocated,
                'cached_gb': cached,
                'utilization_percent': utilization,
                'unified_memory': False
            }
        else:
            memory = psutil.virtual_memory()
            return {
                'device': 'CPU',
                'total_gb': memory.total / (1024**3),
                'available_gb': memory.available / (1024**3),
                'used_gb': memory.used / (1024**3),
                'utilization_percent': memory.percent,
                'unified_memory': False
            }
    
    def optimize_memory(self):
        """Optimize memory usage for CUDA GPU."""
        if self.device.type == 'cuda':
            # Clear CUDA memory cache
            torch.cuda.empty_cache()
        
        # Clear Python memory
        gc.collect()
        
        # Clear PyTorch cache
        if hasattr(torch, 'cuda') and torch.cuda.is_available():
            torch.cuda.empty_cache()


class CudaOPOSimulator(OPOSimulator):
    """OPO Simulator optimized for CUDA GPU."""
    
    def __init__(self, crystal_type: str = "MgOsPPLT"):
        super().__init__(crystal_type)
        self.cuda_optimizer = CudaOptimizer()
        self.device = self.cuda_optimizer.device
        
        # Override device in constants for CUDA
        global DEVICE
        DEVICE = self.device
        
        print(f"🚀 CUDA Optimized OPO Simulator initialized")
        print(f"   Device: {self.device}")
        print(f"   Crystal: {crystal_type}")
    
    def setup_crystal(self, **kwargs) -> MgOsPPLT:
        """Setup crystal with CUDA optimizations."""
        print(f"\n🔬 Setting up {self.crystal_type} crystal for CUDA...")
        
        # Use optimized parameters for CUDA
        crystal_params = {
            'Lcr': kwargs.get('Lcr', 5000.0),  # 5mm crystal
            'T': kwargs.get('T', 57.0),        # Optimal temperature
            'Lambda': kwargs.get('Lambda', 7.97),  # QPM period
            'lp': kwargs.get('lp', 0.532),     # Green pump
            'ls': kwargs.get('ls', 1.064),     # Near-IR signal
            'li': kwargs.get('li', 1.064),     # Near-IR idler
        }
        
        crystal = MgOsPPLT(**crystal_params)
        
        # Move crystal tensors to CUDA if available
        if self.device.type == 'cuda':
            for attr in dir(crystal):
                if attr.startswith('_') or callable(getattr(crystal, attr)):
                    continue
                value = getattr(crystal, attr)
                if isinstance(value, torch.Tensor):
                    setattr(crystal, attr, value.to(self.device))
        
        print(f"✅ Crystal setup completed for CUDA")
        return crystal
    
    def setup_fields(self, power: float, waist: float, **kwargs) -> Any:
        """Setup fields with CUDA memory optimization."""
        print(f"\n⚡ Setting up electric fields for CUDA...")
        
        # Use optimized field parameters
        field_params = {
            'power': power,
            'waist': waist,
            'field_type': kwargs.get('field_type', 'gaussian'),
            'fwhm': kwargs.get('fwhm', 1.0),  # 1ps FWHM for CUDA
        }
        
        fields = super().setup_fields(**field_params)
        
        # Optimize memory usage
        self.cuda_optimizer.optimize_memory()
        
        print(f"✅ Fields setup completed for CUDA")
        return fields
    
    def run_optimized_simulation(self, 
                                num_round_trips: int = 1000,
                                save_interval: int = 100) -> Dict[str, Any]:
        """Run optimized simulation for CUDA."""
        print(f"\n🚀 Running CUDA optimized simulation...")
        print(f"   Round trips: {num_round_trips}")
        print(f"   Save interval: {save_interval}")
        
        # Memory optimization before simulation
        self.cuda_optimizer.optimize_memory()
        
        # Ensure solver is set up
        if self.solver is None:
            print("Setting up solver...")
            self.setup_solver()
        
        # Create tqdm progress bar for CUDA simulation
        progress_bar = tqdm(
            total=num_round_trips,
            desc="🚀 CUDA Simulation",
            unit="rounds",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ncols=100,
            colour='blue'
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
                            self.solver._save_round_trip_data(round_trip, self.cuda_optimizer.output_dir)
                        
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
            
            # Add CUDA specific metadata
            results['cuda_metadata'] = {
                'simulation_time_seconds': total_time,
                'round_trips_per_second': num_round_trips / total_time,
                'device': str(self.device),
                'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
                'memory_optimized': True,
                'platform': 'CUDA (NVIDIA GPU)'
            }
            
            # Save results to CUDA output directory
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"cuda_simulation_{timestamp}.json"
            self.cuda_optimizer.save_simulation_data(results, filename)
            
            print(f"\n✅ CUDA simulation completed in {total_time:.2f} seconds")
            print(f"   Performance: {num_round_trips/total_time:.1f} round trips/second")
            
            return results
            
        except Exception as e:
            print(f"❌ Simulation failed: {e}")
            return {'error': str(e)}
        finally:
            # Close progress bar
            progress_bar.close()
            
            # Cleanup and memory optimization
            self.cuda_optimizer.optimize_memory()
    
    def print_cuda_summary(self):
        """Print CUDA specific simulation summary."""
        print(f"\n" + "="*60)
        print(f"CUDA SIMULATION SUMMARY")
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
        
        # CUDA specific info
        memory_info = self.cuda_optimizer.get_memory_info()
        print(f"CUDA GPU Memory:")
        print(f"  Device: {memory_info['device']}")
        if memory_info['device'] == 'CUDA GPU':
            print(f"  GPU: {memory_info['gpu_name']}")
            print(f"  Total: {memory_info['total_gb']:.1f} GB")
            print(f"  Allocated: {memory_info['allocated_gb']:.1f} GB")
            print(f"  Cached: {memory_info['cached_gb']:.1f} GB")
            print(f"  Utilization: {memory_info['utilization_percent']:.1f}%")
        else:
            print(f"  Total: {memory_info['total_gb']:.1f} GB")
            print(f"  Available: {memory_info['available_gb']:.1f} GB")
            print(f"  Used: {memory_info['used_gb']:.1f} GB")
            print(f"  Utilization: {memory_info['utilization_percent']:.1f}%")
        
        print(f"="*60)


def main():
    """Main function for CUDA optimized OPO simulation."""
    print("🚀" + "="*58 + "🚀")
    print("THREE-WAVE MIXING OPO SIMULATOR - CUDA OPTIMIZED")
    print("🚀" + "="*58 + "🚀")
    print("Optimized for NVIDIA GPUs with CUDA support")
    print("Utilizing GPU acceleration and memory optimization")
    print("🚀" + "="*58 + "🚀")
    
    try:
        # Initialize CUDA optimized simulator
        print(f"\n1. Initializing CUDA Optimized Simulator...")
        simulator = CudaOPOSimulator("MgOsPPLT")
        
        # Setup crystal with CUDA optimizations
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
        
        # Setup fields with CUDA optimization
        print(f"\n4. Setting up electric fields...")
        fields = simulator.setup_fields(
            power=10.0,        # 10W input power
            waist=25.0,        # 25μm beam waist
            field_type='gaussian',
            fwhm=1.0           # 1ps FWHM
        )
        
        # Print CUDA summary
        simulator.print_cuda_summary()
        
        # Run optimized simulation
        print(f"\n5. Running CUDA optimized simulation...")
        results = simulator.run_optimized_simulation(
            num_round_trips=1000,
            save_interval=100
        )
        
        if 'error' not in results:
            print(f"\n🎉 CUDA simulation completed successfully!")
            print(f"Results: {len(results)} data points collected")
        else:
            print(f"\n❌ Simulation failed: {results['error']}")
        
        # Cleanup
        print(f"\n6. Cleaning up CUDA resources...")
        simulator.cleanup()
        simulator.cuda_optimizer.optimize_memory()
        
        print(f"\n✅ CUDA simulation completed!")
        
    except Exception as e:
        print(f"\n❌ CUDA simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    # Show help if no arguments provided
    if len(sys.argv) == 1:
        print("🚀 CUDA Optimized OPO Simulation")
        print("Usage: python main-cuda.py [OPTIONS]")
        print("\nOptions:")
        print("  --rounds N           Number of round trips (default: 1000)")
        print("  --power P            Input power in watts (default: 10.0)")
        print("  --waist W            Beam waist in micrometers (default: 25.0)")
        print("  --fwhm F             Pulse FWHM in picoseconds (default: 1.0)")
        print("  --monitor-memory     Enable memory monitoring")
        print("  --save-interval I    Data save interval (default: 100)")
        print("  --help               Show this help message")
        print("\nExamples:")
        print("  python main-cuda.py --rounds 2000 --power 20")
        print("  python main-cuda.py --monitor-memory --rounds 500")
        print("  python main-cuda.py --waist 30 --fwhm 2.0")
        print("\nPress Enter to continue with default settings, or Ctrl+C to exit...")
        try:
            input()
        except KeyboardInterrupt:
            print("\nExiting...")
            sys.exit(0)
    
    sys.exit(main())
