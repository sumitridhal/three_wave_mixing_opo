"""
Crystal classes for nonlinear optical materials.

This module implements various nonlinear crystal types with
temperature-dependent Sellmeier equations and dispersion properties.
"""

import torch
import torch.jit
from abc import ABC, abstractmethod
from typing import Tuple, Optional
from .lib.constants import PI, C, DTYPE, DEVICE
from .lib.operators import complex_exp

class CrystalBase(ABC):
    """Abstract base class for nonlinear crystals."""
    
    def __init__(self, Lcr: float, T: float, Lambda: float, 
                 lp: float, ls: float, li: float):
        self.Lcr = Lcr          # Crystal length [μm]
        self.T = T              # Temperature [°C]
        self.Lambda = Lambda    # QPM grating period [μm]
        self.lp = lp            # Pump wavelength [μm]
        self.ls = ls            # Signal wavelength [μm]
        self.li = li            # Idler wavelength [μm]
        
        # Initialize properties
        self._initialize_properties()
    
    @abstractmethod
    def _initialize_properties(self):
        """Initialize crystal-specific properties."""
        pass
    
    @abstractmethod
    def n(self, L: float, T: float) -> float:
        """Calculate refractive index at wavelength L and temperature T."""
        pass
    
    @abstractmethod
    def GV(self, L: float, T: float) -> float:
        """Calculate group velocity at wavelength L and temperature T."""
        pass
    
    @abstractmethod
    def GVD(self, L: float, T: float) -> float:
        """Calculate group velocity dispersion at wavelength L and temperature T."""
        pass
    
    @abstractmethod
    def TOD(self, L: float, T: float) -> float:
        """Calculate third order dispersion at wavelength L and temperature T."""
        pass

class MgOsPPLT(CrystalBase):
    """
    Magnesium-doped stoichiometric Periodically Poled Lithium Tantalate.
    
    This is the primary crystal used in the simulation with temperature-dependent
    Sellmeier equations and comprehensive dispersion modeling.
    """
    
    def _initialize_properties(self):
        """Initialize MgO:sPPLT specific properties."""
        self.name = "MgOsPPLT"
        self.C1 = C  # Speed of light in vacuum [μm/ps]
        
        # Nonlinear coefficients
        self.d33 = 11.0e-6  # Effective second-order susceptibility [μm/V]
        self.dQ = 2.0 * self.d33 / PI  # QPM effective nonlinearity [μm/V]
        
        # Absorption coefficients [1/μm]
        self.alpha_crp = 1.57e-6  # Pump linear absorption
        self.alpha_crs = 0.17e-6  # Signal linear absorption
        self.alpha_cri = 0.17e-6  # Idler linear absorption
        
        # Third-order nonlinearity [μm²/V²]
        self.chi3p = 0.0  # χ³ for pump (neglected in this model)
        self.chi3s = 0.0  # χ³ for signal
        self.chi3i = 0.0  # χ³ for idler
        
        # Step size for spatial discretization
        from .lib.constants import NZ
        self.dz = self.Lcr / NZ
        
        # Calculate refractive indices and dispersion properties
        self._calculate_dispersion_properties()
    
    def _calculate_dispersion_properties(self):
        """Calculate dispersion properties for all wavelengths."""
        self.np = self.n(self.lp, self.T)
        self.ns = self.n(self.ls, self.T)
        self.ni = self.n(self.li, self.T)
        
        self.vp = self.GV(self.lp, self.T)
        self.vs = self.GV(self.ls, self.T)
        self.vi = self.GV(self.li, self.T)
        
        self.b2p = self.GVD(self.lp, self.T)
        self.b2s = self.GVD(self.ls, self.T)
        self.b2i = self.GVD(self.li, self.T)
        
        self.b3p = self.TOD(self.lp, self.T)
        self.b3s = self.TOD(self.ls, self.T)
        self.b3i = self.TOD(self.li, self.T)
    
    def n(self, L: float, T: float) -> float:
        """
        Calculate refractive index using Sellmeier equations.
        
        Based on Bruner et al. temperature-dependent Sellmeier equation
        for stoichiometric lithium tantalate.
        """
        # Sellmeier coefficients
        A = 4.502483
        B = 0.007294
        C_coeff = 0.185087
        D = -0.02357
        E = 0.073423
        F = 0.199595
        G = 0.001
        H = 7.99724
        
        # Temperature-dependent corrections
        b = 3.483933e-8 * (T + 273.15)**2
        c = 1.607839e-8 * (T + 273.15)**2
        
        # Sellmeier equation
        n_squared = (A + 
                    (B + b) / (L**2 - (C_coeff + c)**2) + 
                    E / (L**2 - F**2) + 
                    G / (L**2 - H**2) + 
                    D * L**2)
        
        return n_squared**0.5
    
    def _resonances(self, L: float, T: float, p: int) -> float:
        """Auxiliary function for dispersion calculations."""
        B = 0.007294
        C_coeff = 0.185087
        D = -0.02357
        E = 0.073423
        F = 0.199595
        G = 0.001
        H = 7.99724
        
        b = 3.483933e-8 * (T + 273.15)**2
        c = 1.607839e-8 * (T + 273.15)**2
        
        return ((B + b) / (L**2 - (C_coeff + c)**2)**p + 
                E / (L**2 - F**2)**p + 
                G / (L**2 - H**2)**p)
    
    def dndl(self, L: float, T: float) -> float:
        """Calculate first derivative of refractive index w.r.t. wavelength."""
        return -L / self.n(L, T) * (self._resonances(L, T, 2) + 0.02357)
    
    def d2ndl2(self, L: float, T: float) -> float:
        """Calculate second derivative of refractive index w.r.t. wavelength."""
        n_val = self.n(L, T)
        dndl_val = self.dndl(L, T)
        
        term1 = (L / n_val**2 * dndl_val - 1 / n_val) * (self._resonances(L, T, 2) + 0.02357)
        term2 = 4 * L**2 / n_val * self._resonances(L, T, 3)
        
        return term1 + term2
    
    def d3ndl3(self, L: float, T: float) -> float:
        """Calculate third derivative of refractive index w.r.t. wavelength."""
        n_val = self.n(L, T)
        dndl_val = self.dndl(L, T)
        d2ndl2_val = self.d2ndl2(L, T)
        
        A1 = (2 * dndl_val + L * d2ndl2_val) / n_val**2
        A2 = -2 * L * dndl_val**2 / n_val**3
        AA = (A1 + A2) * (self._resonances(L, T, 2) + 0.02357)
        
        B1 = 12 * L / n_val
        B2 = -4 * L**2 / n_val * d2ndl2_val * (1 - 1 / n_val)
        BB = (B1 + B2) * self._resonances(L, T, 3)
        
        CC = -24 * L**3 / n_val * self._resonances(L, T, 4)
        
        return AA + BB + CC
    
    def GV(self, L: float, T: float) -> float:
        """Calculate group velocity: vg(λ) = c/(n(λ) - λ·dn/dλ)."""
        return self.C1 / (self.n(L, T) - L * self.dndl(L, T))
    
    def GVD(self, L: float, T: float) -> float:
        """Calculate group velocity dispersion: β₂(λ) = λ³/(2πc²)·d²n/dλ²."""
        return L**3 * self.d2ndl2(L, T) / (2 * PI * self.C1**2)
    
    def TOD(self, L: float, T: float) -> float:
        """Calculate third order dispersion: β₃(λ) = -λ⁴/(4π²c³)·[3·d²n/dλ² + λ·d³n/dλ³]."""
        return (-L**4 / (4 * PI**2 * self.C1**3) * 
                (3 * self.d2ndl2(L, T) + L * self.d3ndl3(L, T)))
    
    def get_crystal_properties(self) -> dict:
        """Get comprehensive crystal properties for display."""
        return {
            'name': self.name,
            'temperature_c': self.T,
            'pump_wavelength_um': self.lp,
            'signal_wavelength_um': self.ls,
            'idler_wavelength_um': self.li,
            'pump_group_velocity_um_per_ps': self.vp,
            'signal_group_velocity_um_per_ps': self.vs,
            'idler_group_velocity_um_per_ps': self.vi,
            'pump_gvd_ps2_per_um': self.b2p,
            'signal_gvd_ps2_per_um': self.b2s,
            'idler_gvd_ps2_per_um': self.b2i,
            'qpm_nonlinearity_pm_per_v': self.dQ * 1e6,
            'grating_period_um': self.Lambda,
            'pump_absorption_um_minus1': self.alpha_crp,
            'signal_absorption_um_minus1': self.alpha_crs,
            'idler_absorption_um_minus1': self.alpha_cri,
            'step_size_um': self.dz,
            'crystal_length_mm': self.Lcr * 1e-3
        }
    
    def print_crystal_properties(self):
        """Print crystal properties in formatted output."""
        props = self.get_crystal_properties()
        
        print(f"\nCrystal Properties:")
        print(f"  Name: {props['name']}")
        print(f"  Temperature: {props['temperature_c']} °C")
        print(f"  Pump wavelength: {props['pump_wavelength_um']} μm")
        print(f"  Signal wavelength: {props['signal_wavelength_um']} μm")
        print(f"  Idler wavelength: {props['idler_wavelength_um']} μm")
        print(f"  Pump group velocity: {props['pump_group_velocity_um_per_ps']:.3f} μm/ps")
        print(f"  Signal group velocity: {props['signal_group_velocity_um_per_ps']:.3f} μm/ps")
        print(f"  Idler group velocity: {props['idler_group_velocity_um_per_ps']:.3f} μm/ps")
        print(f"  Pump GVD: {props['pump_gvd_ps2_per_um']:.3e} ps²/μm")
        print(f"  Signal GVD: {props['signal_gvd_ps2_per_um']:.3e} ps²/μm")
        print(f"  Idler GVD: {props['idler_gvd_ps2_per_um']:.3e} ps²/μm")
        print(f"  QPM nonlinearity: {props['qpm_nonlinearity_pm_per_v']:.1f} pm/V")
        print(f"  Grating period: {props['grating_period_um']} μm")
        print(f"  Pump absorption: {props['pump_absorption_um_minus1']:.3e} μm⁻¹")
        print(f"  Signal absorption: {props['signal_absorption_um_minus1']:.3e} μm⁻¹")
        print(f"  Idler absorption: {props['idler_absorption_um_minus1']:.3e} μm⁻¹")
        print(f"  Step size: {props['step_size_um']:.3f} μm")
        print(f"  Crystal length: {props['crystal_length_mm']:.1f} mm")

# Placeholder classes for other crystal types
class PPLN(CrystalBase):
    """Periodically Poled Lithium Niobate crystal."""
    def _initialize_properties(self):
        # Implementation for PPLN
        pass
    
    def n(self, L: float, T: float) -> float:
        # PPLN Sellmeier equations
        pass
    
    def GV(self, L: float, T: float) -> float:
        pass
    
    def GVD(self, L: float, T: float) -> float:
        pass
    
    def TOD(self, L: float, T: float) -> float:
        pass

class MgOPPLN(CrystalBase):
    """Magnesium-doped Periodically Poled Lithium Niobate crystal."""
    def _initialize_properties(self):
        # Implementation for MgO:PPLN
        pass
    
    def n(self, L: float, T: float) -> float:
        # MgO:PPLN Sellmeier equations
        pass
    
    def GV(self, L: float, T: float) -> float:
        pass
    
    def GVD(self, L: float, T: float) -> float:
        pass
    
    def TOD(self, L: float, T: float) -> float:
        pass

class OPGaP(CrystalBase):
    """Orientation-Patterned Gallium Phosphide crystal."""
    def _initialize_properties(self):
        # Implementation for OPGaP
        pass
    
    def n(self, L: float, T: float) -> float:
        # OPGaP Sellmeier equations
        pass
    
    def GV(self, L: float, T: float) -> float:
        pass
    
    def GVD(self, L: float, T: float) -> float:
        pass
    
    def TOD(self, L: float, T: float) -> float:
        pass

class ZGP(CrystalBase):
    """Zinc Germanium Phosphide crystal."""
    def _initialize_properties(self):
        # Implementation for ZGP
        pass
    
    def n(self, L: float, T: float) -> float:
        # ZGP Sellmeier equations
        pass
    
    def GV(self, L: float, T: float) -> float:
        pass
    
    def GVD(self, L: float, T: float) -> float:
        pass
    
    def TOD(self, L: float, T: float) -> float:
        pass
