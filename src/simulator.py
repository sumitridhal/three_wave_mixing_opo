"""
Main simulator class for the Three-Wave Mixing OPO simulation.

This module provides the high-level interface for running complete
OPO simulations with various configurations and crystal types.
"""

import torch
from typing import Generic, TypeVar, Optional, List, Dict, Any
from .crystals import MgOsPPLT, CrystalBase
from .cavity import Cavity
from .fields import EFields
from .solver import Solver
from .lib.utils import timing_context, memory_manager
from .lib.constants import DEVICE

CrystalType = TypeVar('CrystalType', bound=CrystalBase)

class OPOSimulator(Generic[CrystalType]):
    """
    Main simulator for Three-Wave Mixing OPO systems.
    
    This class orchestrates the complete simulation including crystal
    setup, cavity configuration, field initialization, and execution
    of the numerical solver.
    """
    
    def __init__(self, crystal_type: str = "MgOsPPLT"):
        """
        Initialize the OPO simulator.
        
        Args:
            crystal_type: Type of crystal to use
        """
        self.crystal_type = crystal_type
        self.crystal = None
        self.cavity = None
        self.fields = None
        self.solver = None
        
        # Simulation parameters
        self.simulation_params = {}
        
        # Check GPU availability
        self._check_device()
        
        # Initialize memory manager
        memory_manager.optimize_memory()
        
        print(f"\nOPO Simulator initialized")
        print(f"  Device: {DEVICE}")
        print(f"  Crystal type: {crystal_type}")
    
    def _check_device(self):
        """Check and display device information."""
        if DEVICE.type == 'cuda':
            props = torch.cuda.get_device_properties(DEVICE)
            print(f"\nGPU Device: {props.name}")
            print(f"  Compute Capability: {props.major}.{props.minor}")
            print(f"  Total Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"  Multiprocessors: {props.multi_processor_count}")
        else:
            print(f"\nUsing CPU for computation")
    
    def setup_crystal(self, Lcr: float, T: float, Lambda: float,
                     lp: float, ls: float, li: float) -> CrystalType:
        """
        Setup the nonlinear crystal.
        
        Args:
            Lcr: Crystal length [μm]
            T: Temperature [°C]
            Lambda: QPM grating period [μm]
            lp: Pump wavelength [μm]
            ls: Signal wavelength [μm]
            li: Idler wavelength [μm]
            
        Returns:
            Configured crystal instance
        """
        if self.crystal_type == "MgOsPPLT":
            self.crystal = MgOsPPLT(Lcr, T, Lambda, lp, ls, li)
        else:
            raise ValueError(f"Unsupported crystal type: {self.crystal_type}")
        
        # Store parameters
        self.simulation_params['crystal'] = {
            'length_um': Lcr,
            'temperature_c': T,
            'grating_period_um': Lambda,
            'pump_wavelength_um': lp,
            'signal_wavelength_um': ls,
            'idler_wavelength_um': li
        }
        
        print(f"\nCrystal setup completed:")
        self.crystal.print_crystal_properties()
        
        return self.crystal
    
    def setup_cavity(self, Lcav: float, R: float, **kwargs) -> Cavity:
        """
        Setup the optical cavity.
        
        Args:
            Lcav: Cavity length [μm]
            R: Mirror reflectivity (0-1)
            **kwargs: Additional cavity parameters
            
        Returns:
            Configured cavity instance
        """
        if self.crystal is None:
            raise ValueError("Crystal must be setup before cavity")
        
        self.cavity = Cavity(self.crystal, Lcav, R)
        
        # Configure intracavity elements
        if 'eom_beta' in kwargs and 'eom_frequency' in kwargs:
            self.cavity.set_eom(kwargs['eom_beta'], kwargs['eom_frequency'])
        
        if 'gdd_factor' in kwargs:
            self.cavity.set_gdd(kwargs['gdd_factor'])
        
        if 'sat_abs' in kwargs:
            sat_params = kwargs['sat_abs']
            self.cavity.set_sat_abs(
                sat_params['I_sat'],
                sat_params['mod_depth'],
                sat_params['q_ns']
            )
        
        # Store parameters
        self.simulation_params['cavity'] = {
            'length_um': Lcav,
            'reflectivity': R,
            'eom': 'eom_beta' in kwargs,
            'gdd': 'gdd_factor' in kwargs,
            'satabs': 'sat_abs' in kwargs
        }
        
        print(f"\nCavity setup completed:")
        self.cavity.print_cavity_info()
        
        return self.cavity
    
    def setup_fields(self, power: float, waist: float, **kwargs) -> EFields:
        """
        Setup electric fields.
        
        Args:
            power: Input power [W]
            waist: Beam waist radius [μm]
            **kwargs: Additional field parameters
            
        Returns:
            Configured fields instance
        """
        if self.crystal is None:
            raise ValueError("Crystal must be setup before fields")
        
        # Get wavelengths from crystal
        lp = self.crystal.lp
        ls = self.crystal.ls
        li = self.crystal.li
        
        self.fields = EFields(lp, ls, li, power, waist, self.crystal)
        
        # Set time/frequency vectors
        if self.cavity:
            self.fields.set_time_freq_vectors(self.cavity.trt)
        else:
            # Default time vector for single pass
            default_trt = 100.0  # ps
            self.fields.set_time_freq_vectors(default_trt)
        
        # Initialize field profiles
        if 'field_type' in kwargs:
            field_type = kwargs['field_type']
            if field_type == 'gaussian':
                fwhm = kwargs.get('fwhm', 1.0)
                self.fields.gaussian_field(power, fwhm)
            else:
                self.fields.cw_field(power)
        else:
            self.fields.cw_field(power)
        
        # Initialize signal and idler
        self.fields.initialize_signal_idler()
        
        # Store parameters
        self.simulation_params['fields'] = {
            'power_w': power,
            'waist_um': waist,
            'field_type': kwargs.get('field_type', 'cw'),
            'fwhm_ps': kwargs.get('fwhm', None),
            'chirp_ps2': kwargs.get('chirp', None)
        }
        
        print(f"\nFields setup completed:")
        self.fields.print_field_info()
        
        return self.fields
    
    def setup_solver(self) -> Solver:
        """Setup the numerical solver."""
        if self.crystal is None or self.fields is None:
            raise ValueError("Crystal and fields must be setup before solver")
        
        self.solver = Solver(self.crystal, self.fields, self.cavity)
        
        print(f"\nSolver setup completed:")
        self.solver.print_simulation_info()
        
        return self.solver
    
    def run_single_pass(self) -> Dict[str, Any]:
        """
        Run single pass simulation through the crystal.
        
        Returns:
            Dictionary with simulation results
        """
        if self.solver is None:
            self.setup_solver()
        
        print(f"\nRunning single pass simulation...")
        
        with timing_context("Single pass simulation"):
            self.solver.run_single_pass()
        
        # Collect results
        results = {
            'simulation_type': 'single_pass',
            'crystal_info': self.crystal.get_crystal_properties(),
            'field_info': self.fields.get_field_info(),
            'final_powers': {
                'pump': float(torch.mean(torch.real(self.fields.Ap * torch.conj(self.fields.Ap)))),
                'signal': float(torch.mean(torch.real(self.fields.As * torch.conj(self.fields.As)))),
                'idler': float(torch.mean(torch.real(self.fields.Ai * torch.conj(self.fields.Ai))))
            }
        }
        
        if self.cavity:
            results['cavity_info'] = self.cavity.get_cavity_info()
        
        return results
    
    def run_opo(self, save_round_trips: Optional[List[int]] = None) -> Dict[str, Any]:
        """
        Run full OPO simulation with multiple round trips.
        
        Args:
            save_round_trips: List of round trips to save data
            
        Returns:
            Dictionary with simulation results
        """
        if self.solver is None:
            self.setup_solver()
        
        if self.cavity is None:
            raise ValueError("Cavity must be setup for OPO simulation")
        
        print(f"\nRunning OPO simulation...")
        
        # Run simulation
        self.solver.run_opo(save_round_trips)
        
        # Collect results
        results = {
            'simulation_type': 'opo',
            'crystal_info': self.crystal.get_crystal_properties(),
            'cavity_info': self.cavity.get_cavity_info(),
            'field_info': self.fields.get_field_info(),
            'final_powers': {
                'pump': float(torch.mean(torch.real(self.fields.Ap * torch.conj(self.fields.Ap)))),
                'signal': float(torch.mean(torch.real(self.fields.As * torch.conj(self.fields.As)))),
                'idler': float(torch.mean(torch.real(self.fields.Ai * torch.conj(self.fields.Ai))))
            },
            'saved_round_trips': save_round_trips or []
        }
        
        return results
    
    def run_quick_test(self) -> Dict[str, Any]:
        """
        Run a quick test simulation with default parameters.
        
        Returns:
            Dictionary with test results
        """
        print(f"\nRunning quick test simulation...")
        
        # Default parameters for quick test
        if self.crystal is None:
            self.setup_crystal(
                Lcr=1000.0,      # 1 mm crystal
                T=57.0,          # 57°C
                Lambda=7.97,     # 7.97 μm grating
                lp=0.532,        # 532 nm pump
                ls=1.064,        # 1064 nm signal
                li=1.064         # 1064 nm idler
            )
        
        if self.cavity is None:
            self.setup_cavity(
                Lcav=5000.0,     # 5 mm cavity
                R=0.98           # 98% reflectivity
            )
        
        if self.fields is None:
            self.setup_fields(
                power=1e-3,      # 1 mW power
                waist=31.0       # 31 μm waist
            )
        
        # Run single pass
        return self.run_single_pass()
    
    def get_simulation_summary(self) -> Dict[str, Any]:
        """Get comprehensive simulation summary."""
        summary = {
            'crystal_type': self.crystal_type,
            'parameters': self.simulation_params,
            'device': str(DEVICE),
            'memory_info': memory_manager.get_memory_info()
        }
        
        if self.crystal:
            summary['crystal_properties'] = self.crystal.get_crystal_properties()
        
        if self.cavity:
            summary['cavity_properties'] = self.cavity.get_cavity_info()
        
        if self.fields:
            summary['field_properties'] = self.fields.get_field_info()
        
        return summary
    
    def print_simulation_summary(self):
        """Print comprehensive simulation summary."""
        summary = self.get_simulation_summary()
        
        print(f"\n{'='*60}")
        print(f"OPO SIMULATION SUMMARY")
        print(f"{'='*60}")
        print(f"Crystal Type: {summary['crystal_type']}")
        print(f"Device: {summary['device']}")
        
        if 'crystal_properties' in summary:
            print(f"\nCrystal Properties:")
            crystal = summary['crystal_properties']
            print(f"  Name: {crystal['name']}")
            print(f"  Length: {crystal['crystal_length_mm']:.1f} mm")
            print(f"  Temperature: {crystal['temperature_c']:.1f} °C")
            print(f"  Grating Period: {crystal['grating_period_um']:.3f} μm")
        
        if 'cavity_properties' in summary:
            print(f"\nCavity Properties:")
            cavity = summary['cavity_properties']
            print(f"  Length: {cavity['cavity_length_um']:.1f} μm")
            print(f"  Reflectivity: {cavity['mirror_reflectivity']:.3f}")
            print(f"  Round-trip Time: {cavity['round_trip_time_ps']:.3f} ps")
            print(f"  Free Spectral Range: {cavity['free_spectral_range_thz']:.3f} THz")
        
        if 'field_properties' in summary:
            print(f"\nField Properties:")
            fields = summary['field_properties']
            print(f"  Pump Wavelength: {fields['pump_wavelength_um']:.3f} μm")
            print(f"  Signal Wavelength: {fields['signal_wavelength_um']:.3f} μm")
            print(f"  Idler Wavelength: {fields['idler_wavelength_um']:.3f} μm")
            print(f"  Total Power: {fields['total_power_w']:.3e} W")
            print(f"  Beam Waist: {fields['beam_waist_um']:.1f} μm")
        
        print(f"\nMemory Usage:")
        memory = summary['memory_info']
        if memory['device'] != 'cpu':
            print(f"  Allocated: {memory['allocated_mb']:.1f} MB")
            print(f"  Cached: {memory['cached_mb']:.1f} MB")
            print(f"  Utilization: {memory['utilization_percent']:.1f}%")
        else:
            print(f"  Device: CPU")
        
        print(f"{'='*60}")
    
    def cleanup(self):
        """Clean up resources and free memory."""
        print(f"\nCleaning up resources...")
        
        try:
            # Clear tensors safely
            if hasattr(self, 'fields') and self.fields is not None:
                if hasattr(self.fields, 'Ap') and self.fields.Ap is not None:
                    del self.fields.Ap
                if hasattr(self.fields, 'As') and self.fields.As is not None:
                    del self.fields.As
                if hasattr(self.fields, 'Ai') and self.fields.Ai is not None:
                    del self.fields.Ai
                if hasattr(self.fields, 'Awp') and self.fields.Awp is not None:
                    del self.fields.Awp
                if hasattr(self.fields, 'Aws') and self.fields.Aws is not None:
                    del self.fields.Aws
                if hasattr(self.fields, 'Awi') and self.fields.Awi is not None:
                    del self.fields.Awi
                if hasattr(self.fields, 't') and self.fields.t is not None:
                    del self.fields.t
                if hasattr(self.fields, 'w') and self.fields.w is not None:
                    del self.fields.w
            
            if hasattr(self, 'solver') and self.solver is not None:
                # Clear solver tensors safely
                solver_attrs = ['k1p', 'k2p', 'k3p', 'k4p', 'k1s', 'k2s', 'k3s', 'k4s', 
                               'k1i', 'k2i', 'k3i', 'k4i', 'auxp', 'auxs', 'auxi']
                for attr in solver_attrs:
                    if hasattr(self.solver, attr) and getattr(self.solver, attr) is not None:
                        delattr(self.solver, attr)
            
            # Clear memory cache
            if 'memory_manager' in globals():
                memory_manager.clear_cache()
            
        except Exception as e:
            # Silently handle cleanup errors
            pass
        
        print(f"Cleanup completed")
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        try:
            # Only cleanup if the object is still valid
            if hasattr(self, 'fields') or hasattr(self, 'solver'):
                self.cleanup()
        except:
            # Silently ignore any errors during destruction
            pass
