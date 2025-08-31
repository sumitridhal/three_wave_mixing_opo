"""
Optical cavity simulation for the OPO system.

This module implements the optical resonator with intracavity elements
including EOM, GDD compensation, and saturable absorber (SESAM).
"""

import torch
import torch.jit
from typing import Generic, TypeVar, Optional, Tuple
from .lib.constants import PI, C, SIZE, DTYPE, DEVICE
from .lib.operators import complex_exp, vectorized_fft, vectorized_fft_shift
from .lib.utils import timing_context

CrystalType = TypeVar('CrystalType')

class Cavity(Generic[CrystalType]):
    """
    Optical cavity simulation with intracavity elements.
    
    This class models the optical resonator including round-trip time,
    free spectral range, and various intracavity elements for
    controlling the laser dynamics.
    """
    
    def __init__(self, crystal: CrystalType, Lcav: float, R: float):
        """
        Initialize the optical cavity.
        
        Args:
            crystal: Crystal instance for dispersion calculations
            Lcav: Cavity length [μm]
            R: Mirror reflectivity (0-1)
        """
        self.crystal = crystal
        self.Lcav = Lcav
        self.R = R
        
        # Calculate cavity properties
        self._calculate_cavity_properties()
        
        # Intracavity elements
        self.gdd = False
        self.satabs = False
        self.eom = False
        
        # Initialize element parameters
        self.gamma = 0.0      # GDD compensation factor
        self.I_sat = 0.0      # Saturation intensity
        self.mod_depth = 0.0  # Modulation depth
        self.q_ns = 0.0       # Non-saturable loss
        self.beta = 0.0       # EOM modulation depth
        self.fpm = 0.0        # EOM frequency
        
        print(f"\nInstance of the class Cavity created.")
        print(f"  Cavity length: {self.Lcav:.1f} μm")
        print(f"  Mirror reflectivity: {self.R:.3f}")
        print(f"  Round-trip time: {self.trt:.3f} ps")
        print(f"  Free spectral range: {self.fsr:.3f} THz")
    
    def _calculate_cavity_properties(self):
        """Calculate fundamental cavity properties."""
        # Round-trip time: τᵣₜ = (Lcav + Lcr(n-1))/c
        self.trt = (self.Lcav + self.crystal.Lcr * (self.crystal.ns - 1)) / C
        
        # Free spectral range: FSR = 1/τᵣₜ
        self.fsr = 1.0 / self.trt
    
    def set_eom(self, beta: float, fpm: float):
        """
        Set electro-optic modulator parameters.
        
        Args:
            beta: Modulation depth
            fpm: Modulation frequency [THz]
        """
        self.eom = True
        self.beta = beta
        self.fpm = fpm
        print(f"Set intracavity EOM with β = {self.beta:.3f}, fpm = {self.fpm:.3f} THz")
    
    def set_gdd(self, gamma: float):
        """
        Set group delay dispersion compensation.
        
        Args:
            gamma: GDD compensation factor (0-1)
        """
        self.gdd = True
        self.gamma = gamma
        print(f"Set {int(100 * self.gamma)}% intracavity GDD compensation.")
    
    def set_sat_abs(self, I_sat: float, mod_depth: float, q_ns: float):
        """
        Set saturable absorber (SESAM) parameters.
        
        Args:
            I_sat: Saturation intensity [W/μm²]
            mod_depth: Modulation depth
            q_ns: Non-saturable loss
        """
        self.satabs = True
        self.I_sat = I_sat
        self.mod_depth = mod_depth
        self.q_ns = q_ns
        print(f"Set saturable absorber: I_sat = {self.I_sat:.3e} W/μm², "
              f"mod_depth = {self.mod_depth:.3f}, q_ns = {self.q_ns:.3f}")
    
    def apply_reflectivity(self, field: torch.Tensor, phase: float = 0.0) -> torch.Tensor:
        """
        Apply mirror reflectivity and phase shift to a field.
        
        Args:
            field: Complex field tensor
            phase: Additional phase shift [radians]
            
        Returns:
            Modified field tensor
        """
        # Create phase factor: √R * e^(iφ)
        phase_factor = torch.sqrt(torch.tensor(self.R, dtype=DTYPE, device=DEVICE))
        phase_tensor = torch.exp(1j * torch.tensor(phase, dtype=DTYPE, device=DEVICE))
        
        # Apply reflectivity and phase
        return field * phase_factor * phase_tensor
    
    def apply_eom(self, field: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """
        Apply electro-optic modulator to a field.
        
        Args:
            field: Complex field tensor
            time: Time vector tensor
            
        Returns:
            Modified field tensor
        """
        if not self.eom:
            return field
        
        # EOM phase modulation: e^(iβ·sin(2π·fpm·t))
        phase_mod = self.beta * torch.sin(2 * PI * self.fpm * time)
        phase_factor = torch.exp(1j * phase_mod)
        
        return field * phase_factor
    
    def apply_gdd_compensation(self, field: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """
        Apply group delay dispersion compensation.
        
        Args:
            field: Complex field tensor
            frequency: Frequency vector tensor
            
        Returns:
            Modified field tensor
        """
        if not self.gdd:
            return field
        
        # Calculate GDD compensation: φ(ω) = -γ·β₂·Lcr·ω²/2
        gdd_compensation = -(self.gamma * self.crystal.b2s * self.crystal.Lcr)
        phase_shift = 0.5 * gdd_compensation * frequency**2
        
        # Apply phase shift
        phase_factor = torch.exp(1j * phase_shift)
        return field * phase_factor
    
    def apply_saturable_absorber(self, field: torch.Tensor, round_trip_time: float) -> torch.Tensor:
        """
        Apply saturable absorber (SESAM) to a field.
        
        Args:
            field: Complex field tensor
            round_trip_time: Cavity round-trip time [ps]
            
        Returns:
            Modified field tensor
        """
        if not self.satabs:
            return field
        
        # Calculate field intensity
        intensity = torch.real(field * torch.conj(field))
        
        # Saturable absorber transmission: T = (1 - q_ns) / (1 + I/I_sat) + q_ns
        transmission = ((1 - self.q_ns) / (1 + intensity / self.I_sat) + 
                      self.q_ns)
        
        # Apply transmission
        return field * torch.sqrt(transmission)
    
    def get_cavity_info(self) -> dict:
        """Get comprehensive cavity information."""
        return {
            'cavity_length_um': self.Lcav,
            'mirror_reflectivity': self.R,
            'round_trip_time_ps': self.trt,
            'free_spectral_range_thz': self.fsr,
            'has_eom': self.eom,
            'has_gdd': self.gdd,
            'has_satabs': self.satabs,
            'eom_beta': self.beta,
            'eom_frequency_thz': self.fpm,
            'gdd_compensation_factor': self.gamma,
            'saturation_intensity_w_per_um2': self.I_sat,
            'modulation_depth': self.mod_depth,
            'non_saturable_loss': self.q_ns
        }
    
    def print_cavity_info(self):
        """Print cavity information in formatted output."""
        info = self.get_cavity_info()
        
        print(f"\nCavity Information:")
        print(f"  Length: {info['cavity_length_um']:.1f} μm")
        print(f"  Mirror reflectivity: {info['mirror_reflectivity']:.3f}")
        print(f"  Round-trip time: {info['round_trip_time_ps']:.3f} ps")
        print(f"  Free spectral range: {info['free_spectral_range_thz']:.3f} THz")
        print(f"  EOM: {'Yes' if info['has_eom'] else 'No'}")
        if info['has_eom']:
            print(f"    β = {info['eom_beta']:.3f}")
            print(f"    Frequency = {info['eom_frequency_thz']:.3f} THz")
        print(f"  GDD compensation: {'Yes' if info['has_gdd'] else 'No'}")
        if info['has_gdd']:
            print(f"    Factor = {info['gdd_compensation_factor']:.3f}")
        print(f"  Saturable absorber: {'Yes' if info['has_satabs'] else 'No'}")
        if info['has_satabs']:
            print(f"    I_sat = {info['saturation_intensity_w_per_um2']:.3e} W/μm²")
            print(f"    Mod depth = {info['modulation_depth']:.3f}")
            print(f"    q_ns = {info['non_saturable_loss']:.3f}")
    
    def calculate_threshold_power(self, waist: float) -> float:
        """
        Calculate threshold power for the OPO.
        
        Args:
            waist: Beam waist radius [μm]
            
        Returns:
            Threshold power [W]
        """
        from .lib.constants import EPS0
        
        # Calculate threshold intensity
        alphas = 0.5 * ((1 - self.R) + self.crystal.alpha_crs * self.crystal.Lcr)
        alphai = alphas
        
        # Threshold intensity formula
        Ith = (EPS0 * C * self.crystal.np * self.crystal.ns * self.crystal.ni * 
               self.crystal.ls * self.crystal.li * 
               (1 / self.crystal.dQ / self.crystal.Lcr / PI)**2 * 
               alphas * alphai / 8)
        
        # Convert to power
        Pth = Ith * (waist**2 * PI)
        
        return Pth
    
    def get_round_trip_phase(self, wavelength: float, refractive_index: float) -> float:
        """
        Calculate round-trip phase for a given wavelength.
        
        Args:
            wavelength: Wavelength [μm]
            refractive_index: Refractive index
            
        Returns:
            Round-trip phase [radians]
        """
        # Phase = 2π * optical_path_length / wavelength
        optical_path = self.Lcav + self.crystal.Lcr * (refractive_index - 1)
        phase = 2 * PI * optical_path / wavelength
        
        return phase
