"""
Electric field management for the OPO simulation.

This module handles the initialization, evolution, and management
of the pump, signal, and idler electric fields.
"""

import torch
import torch.jit
import numpy as np
from typing import Generic, TypeVar, Tuple, Optional
from .lib.constants import PI, C, EPS0, SIZE, DTYPE, CDTYPE, DEVICE
from .lib.operators import complex_linspace, fft_shift_1d, ifft_shift_1d
from .lib.utils import timing_context

CrystalType = TypeVar('CrystalType')

class EFields(Generic[CrystalType]):
    """
    Electric field management for three-wave mixing.
    
    This class handles the initialization and management of pump,
    signal, and idler electric fields with various profiles and
    noise characteristics.
    """
    
    def __init__(self, lp: float, ls: float, li: float, power: float, 
                 waist: float, crystal: CrystalType):
        """
        Initialize electric fields.
        
        Args:
            lp: Pump wavelength [μm]
            ls: Signal wavelength [μm]
            li: Idler wavelength [μm]
            power: Input power [W]
            waist: Beam waist radius [μm]
            crystal: Crystal instance for properties
        """
        self.lp = lp
        self.ls = ls
        self.li = li
        self.power = power
        self.waist = waist
        self.crystal = crystal
        
        # Initialize field tensors
        self._initialize_field_tensors()
        
        # Calculate wave vectors and coupling coefficients
        self._calculate_wave_properties()
        
        # Set resonant fields (pump, signal, idler)
        self.res_fields = (False, True, True)  # (pump, signal, idler)
        
        print(f"\nInstance of the class EFields created.")
        print(f"  Pump wavelength: {self.lp:.3f} μm")
        print(f"  Signal wavelength: {self.ls:.3f} μm")
        print(f"  Idler wavelength: {self.li:.3f} μm")
        print(f"  Power: {self.power:.3e} W")
        print(f"  Waist: {self.waist:.1f} μm")
    
    def _initialize_field_tensors(self):
        """Initialize field tensors with proper dimensions."""
        # Complex field tensors - Updated for higher precision
        self.Ap = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)  # Pump
        self.As = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)  # Signal
        self.Ai = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)  # Idler
        
        # Frequency domain fields
        self.Awp = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.Aws = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.Awi = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        
        # Time and frequency vectors
        self.t = torch.zeros(SIZE, dtype=DTYPE, device=DEVICE)
        self.F = torch.zeros(SIZE, dtype=DTYPE, device=DEVICE)
        self.w = torch.zeros(SIZE, dtype=DTYPE, device=DEVICE)
    
    def _calculate_wave_properties(self):
        """Calculate wave vectors and coupling coefficients."""
        # Wave vectors: k = 2π·dQ/(n·λ)
        self.kp = 2 * PI * self.crystal.dQ / (self.crystal.np * self.lp)
        self.ks = 2 * PI * self.crystal.dQ / (self.crystal.ns * self.ls)
        self.ki = 2 * PI * self.crystal.dQ / (self.crystal.ni * self.li)
        
        # Phase mismatch: Δk = kp - ks - ki - 2π/Λ
        self.dk = 2 * PI * (self.crystal.np / self.lp - 
                           self.crystal.ns / self.ls - 
                           self.crystal.ni / self.li - 
                           1 / self.crystal.Lambda)
        
        # Group velocities for dispersion calculations
        self.vp = self.crystal.GV(self.lp, self.crystal.T)
        self.vs = self.crystal.GV(self.ls, self.crystal.T)
        self.vi = self.crystal.GV(self.li, self.crystal.T)
        
        # Group velocity mismatch: Δ(1/vg)
        self.dkp = (1 / self.vp - 1 / self.vs)
    
    def set_time_freq_vectors(self, round_trip_time: float):
        """
        Set time and frequency vectors for FFT operations.
        
        Args:
            round_trip_time: Cavity round-trip time [ps]
        """
        # Time vector: centered around zero
        dt = round_trip_time / SIZE
        t_max = round_trip_time / 2
        
        self.t = torch.linspace(-t_max, t_max - dt, SIZE, dtype=DTYPE, device=DEVICE)
        
        # Frequency vector: FFT of time vector
        self.w = torch.fft.fftfreq(SIZE, dt, dtype=DTYPE, device=DEVICE)
        
        # Frequency spacing
        self.dk = 2 * PI / round_trip_time
        
        print(f"  Time resolution: {dt:.3e} ps")
        print(f"  Frequency resolution: {self.dk/(2*PI):.3e} THz")
    
    def cw_field(self, power: float) -> None:
        """Initialize continuous wave (CW) fields.
        
        Args:
            power: Input power in watts
        """
        # Calculate intensity from power and beam waist
        intensity = power / (PI * self.waist**2)
        
        # Calculate field amplitudes using Poynting vector
        # I = (1/2) * n * ε₀ * c * |E|²
        # |E| = sqrt(2I / (n * ε₀ * c))
        Ap0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.np * EPS0 * C), dtype=DTYPE, device=DEVICE))
        As0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.ns * EPS0 * C), dtype=DTYPE, device=DEVICE))
        Ai0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.ni * EPS0 * C), dtype=DTYPE, device=DEVICE))
        
        # Initialize fields with constant amplitude
        self.Ap = (Ap0 * torch.ones(SIZE, dtype=DTYPE, device=DEVICE)).to(CDTYPE)
        # Only reset signal and idler to zeros if they are currently zeros (initial setup)
        # During repumping, preserve the existing signal and idler fields
        if torch.sum(torch.abs(self.As)) == 0 and torch.sum(torch.abs(self.Ai)) == 0:
            self.As = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
            self.Ai = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        
        # print(f"CW fields initialized with power {power} W")
        # print(f"  Pump amplitude: {Ap0:.3e} V/μm")
        # print(f"  Signal amplitude: {As0:.3e} V/μm")
        # print(f"  Idler amplitude: {Ai0:.3e} V/μm")

    def gaussian_field(self, power: float, fwhm: float) -> None:
        """Initialize Gaussian pulse fields.
        
        Args:
            power: Input power in watts
            fwhm: Full width at half maximum in picoseconds
        """
        # Calculate intensity from power and beam waist
        intensity = power / (PI * self.waist**2)
        
        # Calculate field amplitudes
        Ap0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.np * EPS0 * C), dtype=DTYPE, device=DEVICE))
        As0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.ns * EPS0 * C), dtype=DTYPE, device=DEVICE))
        Ai0 = torch.sqrt(torch.tensor(2.0 * intensity / (self.crystal.ni * EPS0 * C), dtype=DTYPE, device=DEVICE))
        
        # Gaussian pulse parameters
        # FWHM = 2 * sqrt(2 * ln(2)) * σ
        # σ = FWHM / (2 * sqrt(2 * ln(2)))
        log2_val = torch.log(torch.tensor(2.0, dtype=DTYPE, device=DEVICE))
        sigma = fwhm / (2 * torch.sqrt(2.0 * log2_val))
        
        # Time offset for pulse center
        sqrt2_val = torch.sqrt(torch.tensor(2.0, dtype=DTYPE, device=DEVICE))
        t0 = fwhm * sqrt2_val / (2 * torch.sqrt(2.0 * log2_val))
        
        # Gaussian envelope
        envelope = torch.exp(-0.5 * ((self.t - t0) / sigma)**2)
        
        # Initialize fields with Gaussian envelope
        self.Ap = (Ap0 * envelope).to(CDTYPE)
        self.As = (As0 * envelope).to(CDTYPE)
        self.Ai = (Ai0 * envelope).to(CDTYPE)
        
        print(f"Gaussian fields initialized with power {power} W, FWHM {fwhm} ps")
        print(f"  Pump amplitude: {Ap0:.3e} V/μm")
        print(f"  Signal amplitude: {As0:.3e} V/μm")
        print(f"  Idler amplitude: {Ai0:.3e} V/μm")
        print(f"  Pulse width (σ): {sigma:.3f} ps")
    
    def noise_generator(self, field: torch.Tensor, noise_level: float = 1e-15):
        """
        Generate quantum noise for signal and idler fields.
        This method generates noise with the same parameters as the C++ code.
        
        Args:
            field: Input field tensor
            noise_level: Standard deviation of the noise (default: 1e-15 to match C++)
        """
        if field.dtype.is_complex:
            # Complex field: add noise to real and imaginary parts
            noise_real = torch.randn_like(torch.real(field)) * noise_level
            noise_imag = torch.randn_like(torch.imag(field)) * noise_level
            field.add_(torch.complex(noise_real, noise_imag))
        else:
            # Real field: add noise directly
            noise = torch.randn_like(field) * noise_level
            field.add_(noise)
    
    def initialize_signal_idler(self):
        """Initialize signal and idler fields with noise."""
        # Initialize signal field with noise
        self.noise_generator(self.As)
        
        # Set idler equal to signal (common assumption)
        self.Ai = self.As.clone()
        
        print(f"  Signal and idler fields initialized with quantum noise")
    
    def get_field_intensities(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get field intensities |A|²."""
        Ip = torch.real(self.Ap * torch.conj(self.Ap))
        Is = torch.real(self.As * torch.conj(self.As))
        Ii = torch.real(self.Ai * torch.conj(self.Ai))
        
        return Ip, Is, Ii
    
    def get_field_phases(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get field phases arg(A)."""
        φp = torch.angle(self.Ap)
        φs = torch.angle(self.As)
        φi = torch.angle(self.Ai)
        
        return φp, φs, φi
    
    def get_total_power(self) -> float:
        """Calculate total power in all fields."""
        Ip, Is, Ii = self.get_field_intensities()
        
        # Convert intensity to power
        Pp = torch.mean(Ip) * PI * self.waist**2
        Ps = torch.mean(Is) * PI * self.waist**2
        Pi = torch.mean(Ii) * PI * self.waist**2
        
        return float(Pp + Ps + Pi)
    
    def normalize_fields(self, target_power: float):
        """
        Normalize fields to target power.
        
        Args:
            target_power: Target total power [W]
        """
        current_power = self.get_total_power()
        scale_factor = torch.sqrt(torch.tensor(target_power / current_power, device=DEVICE))
        
        self.Ap *= scale_factor
        self.As *= scale_factor
        self.Ai *= scale_factor
        
        print(f"  Fields normalized to {target_power:.3e} W")
    
    def save_fields(self, filename_prefix: str, output_dir: str = "output"):
        """
        Save field data to files.
        
        Args:
            filename_prefix: Prefix for output filenames
            output_dir: Directory path for saving data (default: "output")
        """
        import os
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Save pump field
        torch.save(torch.real(self.Ap), os.path.join(output_dir, f"{filename_prefix}_pump_real.pt"))
        torch.save(torch.imag(self.Ap), os.path.join(output_dir, f"{filename_prefix}_pump_imag.pt"))
        
        # Save signal field
        torch.save(torch.real(self.As), os.path.join(output_dir, f"{filename_prefix}_signal_real.pt"))
        torch.save(torch.imag(self.As), os.path.join(output_dir, f"{filename_prefix}_signal_imag.pt"))
        
        # Save idler field
        torch.save(torch.real(self.Ai), os.path.join(output_dir, f"{filename_prefix}_idler_real.pt"))
        torch.save(torch.imag(self.Ai), os.path.join(output_dir, f"{filename_prefix}_idler_imag.pt"))
        
        # Save time vector
        torch.save(self.t, os.path.join(output_dir, f"{filename_prefix}_time.pt"))
        
        print(f"  Fields saved with prefix: {filename_prefix} in directory: {output_dir}")
    
    def load_fields(self, filename_prefix: str):
        """
        Load field data from files.
        
        Args:
            filename_prefix: Prefix for input filenames
        """
        # Load pump field
        real_part = torch.load(f"{filename_prefix}_pump_real.pt", map_location=DEVICE)
        imag_part = torch.load(f"{filename_prefix}_pump_imag.pt", map_location=DEVICE)
        self.Ap = torch.complex(real_part, imag_part)
        
        # Load signal field
        real_part = torch.load(f"{filename_prefix}_signal_real.pt", map_location=DEVICE)
        imag_part = torch.load(f"{filename_prefix}_signal_imag.pt", map_location=DEVICE)
        self.As = torch.complex(real_part, imag_part)
        
        # Load idler field
        real_part = torch.load(f"{filename_prefix}_idler_real.pt", map_location=DEVICE)
        imag_part = torch.load(f"{filename_prefix}_idler_imag.pt", map_location=DEVICE)
        self.Ai = torch.complex(real_part, imag_part)
        
        # Load time vector
        self.t = torch.load(f"{filename_prefix}_time.pt", map_location=DEVICE)
        
        print(f"  Fields loaded from prefix: {filename_prefix}")
    
    def get_field_info(self) -> dict:
        """Get comprehensive field information."""
        Ip, Is, Ii = self.get_field_intensities()
        φp, φs, φi = self.get_field_phases()
        
        return {
            'pump_wavelength_um': self.lp,
            'signal_wavelength_um': self.ls,
            'idler_wavelength_um': self.li,
            'total_power_w': self.get_total_power(),
            'beam_waist_um': self.waist,
            'pump_peak_intensity_w_per_um2': float(torch.max(Ip)),
            'signal_peak_intensity_w_per_um2': float(torch.max(Is)),
            'idler_peak_intensity_w_per_um2': float(torch.max(Ii)),
            'pump_phase_range_rad': (float(torch.min(φp)), float(torch.max(φp))),
            'signal_phase_range_rad': (float(torch.min(φs)), float(torch.max(φs))),
            'idler_phase_range_rad': (float(torch.min(φi)), float(torch.max(φi))),
            'resonant_fields': self.res_fields,
            'phase_mismatch_um_minus1': float(self.dk),
            'group_velocity_mismatch_ps_per_um': float(self.dkp)
        }
    
    def print_field_info(self):
        """Print field information in formatted output."""
        info = self.get_field_info()
        
        print(f"\nField Information:")
        print(f"  Pump wavelength: {info['pump_wavelength_um']:.3f} μm")
        print(f"  Signal wavelength: {info['signal_wavelength_um']:.3f} μm")
        print(f"  Idler wavelength: {info['idler_wavelength_um']:.3f} μm")
        print(f"  Total power: {info['total_power_w']:.3e} W")
        print(f"  Beam waist: {info['beam_waist_um']:.1f} μm")
        print(f"  Pump peak intensity: {info['pump_peak_intensity_w_per_um2']:.3e} W/μm²")
        print(f"  Signal peak intensity: {info['signal_peak_intensity_w_per_um2']:.3e} W/μm²")
        print(f"  Idler peak intensity: {info['idler_peak_intensity_w_per_um2']:.3e} W/μm²")
        print(f"  Resonant fields: Pump={info['resonant_fields'][0]}, "
              f"Signal={info['resonant_fields'][1]}, Idler={info['resonant_fields'][2]}")
        print(f"  Phase mismatch: {info['phase_mismatch_um_minus1']:.3e} μm⁻¹")
        print(f"  Group velocity mismatch: {info['group_velocity_mismatch_ps_per_um']:.3e} ps/μm")
