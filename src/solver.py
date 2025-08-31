"""
Numerical solver for the three-wave mixing OPO simulation.

This module implements the Split-Step Fourier Method (SSFM) with
4th order Runge-Kutta (RK4) integration for solving the coupled
nonlinear Schrödinger equations.
"""

import torch
import torch.jit
from typing import Generic, TypeVar, List, Optional, Tuple
from .lib.constants import PI, SIZE, DTYPE, DEVICE
from .lib.operators import vectorized_fft, vectorized_fft_shift, complex_exp
from .lib.utils import timing_context, validate_simulation_state, get_progress_tracker

CrystalType = TypeVar('CrystalType')

class Solver(Generic[CrystalType]):
    """
    Numerical solver for three-wave mixing evolution.
    
    This class implements the Split-Step Fourier Method (SSFM) with
    RK4 integration for solving the coupled nonlinear equations
    governing the evolution of pump, signal, and idler fields.
    """
    
    def __init__(self, crystal: CrystalType, fields, cavity=None):
        """
        Initialize the solver.
        
        Args:
            crystal: Crystal instance for material properties
            fields: EFields instance for field management
            cavity: Optional Cavity instance for round-trip evolution
        """
        self.crystal = crystal
        self.fields = fields
        self.cavity = cavity
        
        # Initialize RK4 coefficients
        self._initialize_rk4_coefficients()
        
        print(f"\nInstance of the class Solver created.")
        print(f"  Crystal: {crystal.name}")
        print(f"  Grid size: {SIZE}")
        print(f"  Step size: {crystal.dz:.3f} μm")
    
    def _initialize_rk4_coefficients(self):
        """Initialize RK4 integration coefficients."""
        # RK4 coefficients for pump, signal, and idler
        self.k1p = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k2p = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k3p = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k4p = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        
        self.k1s = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k2s = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k3s = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k4s = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        
        self.k1i = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k2i = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k3i = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.k4i = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        
        # Auxiliary arrays for calculations
        self.auxp = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.auxs = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
        self.auxi = torch.zeros(SIZE, dtype=torch.complex64, device=DEVICE)
    
    def _linear_operator(
        self,
        field: torch.Tensor,
        frequency: torch.Tensor,
        group_velocity: float,
        gvd: float,
        tod: float,
        absorption: float,
        z: float
    ) -> torch.Tensor:
        """Apply linear operator (dispersion + absorption) to field.
        
        This operator handles:
        - Group velocity dispersion (GVD)
        - Third-order dispersion (TOD)
        - Absorption losses
        
        Args:
            field: Input electric field tensor
            frequency: Angular frequency tensor
            group_velocity: Group velocity
            gvd: Group velocity dispersion coefficient
            tod: Third-order dispersion coefficient
            absorption: Absorption coefficient
            z: Propagation distance
            
        Returns:
            Field after linear operator application
        """
        # Phase evolution: φ(ω) = ω·(1/vg - 1/vs) + 0.5·ω²·β₂ + ω³·β₃/6
        phase = (z * frequency * (1/group_velocity - 1/self.fields.vs) + 
                0.5 * z * frequency**2 * gvd + 
                z * frequency**3 * tod / 6)
        
        # Apply phase shift and absorption
        result = field * torch.exp(1j * phase - z * absorption / 2)
        
        return result
    
    def _nonlinear_operator(self, z: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply nonlinear operator (three-wave mixing).
        
        Args:
            z: Current position [μm]
            
        Returns:
            Tuple of (dAp/dz, dAs/dz, dAi/dz)
        """
        # Nonlinear coupling coefficients
        κp = self.fields.kp
        κs = self.fields.ks
        κi = self.fields.ki
        
        # Phase mismatch factor
        Δk = self.fields.dk
        
        # Three-wave mixing equations
        # dAp/dz = iκp·As·Ai·exp(iΔk·z)
        dAp_dz = 1j * κp * self.fields.As * self.fields.Ai * torch.exp(1j * Δk * z)
        
        # dAs/dz = iκs·Ap·Ai*·exp(-iΔk·z)
        dAs_dz = 1j * κs * self.fields.Ap * torch.conj(self.fields.Ai) * torch.exp(-1j * Δk * z)
        
        # dAi/dz = iκi·Ap·As*·exp(-iΔk·z)
        dAi_dz = 1j * κi * self.fields.Ap * torch.conj(self.fields.As) * torch.exp(-1j * Δk * z)
        
        return dAp_dz, dAs_dz, dAi_dz
    
    def _rk4_step(self, z: float, dz: float):
        """
        Perform one RK4 integration step.
        
        Args:
            z: Current position [μm]
            dz: Step size [μm]
        """
        # k1 = f(z, A)
        k1p, k1s, k1i = self._nonlinear_operator(z)
        self.k1p.copy_(k1p)
        self.k1s.copy_(k1s)
        self.k1i.copy_(k1i)
        
        # k2 = f(z + dz/2, A + k1·dz/2)
        self.auxp.copy_(self.fields.Ap + 0.5 * self.k1p * dz)
        self.auxs.copy_(self.fields.As + 0.5 * self.k1s * dz)
        self.auxi.copy_(self.fields.Ai + 0.5 * self.k1i * dz)
        
        k2p, k2s, k2i = self._nonlinear_operator(z + dz/2)
        self.k2p.copy_(k2p)
        self.k2s.copy_(k2s)
        self.k2i.copy_(k2i)
        
        # k3 = f(z + dz/2, A + k2·dz/2)
        self.auxp.copy_(self.fields.Ap + 0.5 * self.k2p * dz)
        self.auxs.copy_(self.fields.As + 0.5 * self.k2s * dz)
        self.auxi.copy_(self.fields.Ai + 0.5 * self.k2i * dz)
        
        k3p, k3s, k3i = self._nonlinear_operator(z + dz/2)
        self.k3p.copy_(k3p)
        self.k3s.copy_(k3s)
        self.k3i.copy_(k3i)
        
        # k4 = f(z + dz, A + k3·dz)
        self.auxp.copy_(self.fields.Ap + self.k3p * dz)
        self.auxs.copy_(self.fields.As + self.k3s * dz)
        self.auxi.copy_(self.fields.Ai + self.k3i * dz)
        
        k4p, k4s, k4i = self._nonlinear_operator(z + dz)
        self.k4p.copy_(k4p)
        self.k4s.copy_(k4s)
        self.k4i.copy_(k4i)
        
        # Update fields: A = A + (k1 + 2k2 + 2k3 + k4)·dz/6
        self.fields.Ap.add_(dz/6 * (self.k1p + 2*self.k2p + 2*self.k3p + self.k4p))
        self.fields.As.add_(dz/6 * (self.k1s + 2*self.k2s + 2*self.k3s + self.k4s))
        self.fields.Ai.add_(dz/6 * (self.k1i + 2*self.k2i + 2*self.k3i + self.k4i))
    
    def _dispersion_step(self, dz: float):
        """
        Apply dispersion compensation step.
        
        Args:
            dz: Step size [μm]
        """
        # Transform to frequency domain
        self.fields.Awp = vectorized_fft(self.fields.Ap, inverse=False)
        self.fields.Aws = vectorized_fft(self.fields.As, inverse=False)
        self.fields.Awi = vectorized_fft(self.fields.Ai, inverse=False)
        
        # Apply linear operators
        self.fields.Awp = self._linear_operator(
            self.fields.Awp, self.fields.w,
            self.crystal.vp, self.crystal.b2p, self.crystal.b3p,
            self.crystal.alpha_crp, dz
        )
        
        self.fields.Aws = self._linear_operator(
            self.fields.Aws, self.fields.w,
            self.crystal.vs, self.crystal.b2s, self.crystal.b3s,
            self.crystal.alpha_crs, dz
        )
        
        self.fields.Awi = self._linear_operator(
            self.fields.Awi, self.fields.w,
            self.crystal.vi, self.crystal.b2i, self.crystal.b3i,
            self.crystal.alpha_cri, dz
        )
        
        # Transform back to time domain
        self.fields.Ap = vectorized_fft(self.fields.Awp, inverse=True) / SIZE
        self.fields.As = vectorized_fft(self.fields.Aws, inverse=True) / SIZE
        self.fields.Ai = vectorized_fft(self.fields.Awi, inverse=True) / SIZE
    
    def ssfm(self):
        """
        Execute Split-Step Fourier Method (SSFM).
        
        This method combines linear (dispersion) and nonlinear
        (three-wave mixing) operators using operator splitting.
        """
        dz = self.crystal.dz
        
        # SSFM: Linear(dz/2) -> Nonlinear(dz) -> Linear(dz/2)
        for z in torch.arange(0, self.crystal.Lcr, dz, device=DEVICE):
            # Linear step (half)
            self._dispersion_step(dz/2)
            
            # Nonlinear step (full)
            self._rk4_step(z, dz)
            
            # Linear step (half)
            self._dispersion_step(dz/2)
    
    def run_single_pass(self):
        """Run single pass through the crystal."""
        with timing_context("Single pass simulation"):
            self.ssfm()
    
    def run_opo(self, save_round_trips: Optional[List[int]] = None):
        """
        Run full OPO simulation with multiple round trips.
        
        Args:
            save_round_trips: List of round trips to save data
        """
        if save_round_trips is None:
            save_round_trips = []
        
        from .lib.constants import NRT
        
        # Initialize progress tracking
        progress = get_progress_tracker(NRT, "OPO simulation")
        
        with timing_context("OPO simulation"):
            for round_trip in range(NRT):
                # Run SSFM through crystal
                self.ssfm()
                
                # Apply intracavity elements
                if self.cavity:
                    self._apply_intracavity_elements()
                    
                    # Apply boundary conditions for resonant fields
                    if self.fields.res_fields[1]:  # Signal resonant
                        self.fields.As = self.cavity.apply_reflectivity(self.fields.As)
                    if self.fields.res_fields[2]:  # Idler resonant
                        self.fields.Ai = self.cavity.apply_reflectivity(self.fields.Ai)
                    
                    # Repump with continuous wave
                    self.fields.cw_field(self.fields.power)
                
                # Save data at specified round trips
                if round_trip in save_round_trips:
                    self._save_round_trip_data(round_trip)
                
                # Validate simulation state
                if round_trip % (NRT // 10) == 0:
                    if not validate_simulation_state(
                        self.fields.Ap, self.fields.As, self.fields.Ai, round_trip
                    ):
                        print(f"Simulation failed at round trip {round_trip}")
                        break
                
                # Update progress
                progress.update()
    
    def _apply_intracavity_elements(self):
        """Apply intracavity elements (EOM, GDD, SESAM)."""
        if not self.cavity:
            return
        
        # Electro-optic modulator
        if self.cavity.eom:
            self.fields.As = self.cavity.apply_eom(self.fields.As, self.fields.t)
            self.fields.Ai = self.cavity.apply_eom(self.fields.Ai, self.fields.t)
        
        # Group delay dispersion compensation
        if self.cavity.gdd:
            self.fields.As = self.cavity.apply_gdd_compensation(
                self.fields.As, self.fields.w
            )
            self.fields.Ai = self.cavity.apply_gdd_compensation(
                self.fields.Ai, self.fields.w
            )
        
        # Saturable absorber (SESAM)
        if self.cavity.satabs:
            self.fields.As = self.cavity.apply_saturable_absorber(
                self.fields.As, self.cavity.trt
            )
            self.fields.Ai = self.cavity.apply_saturable_absorber(
                self.fields.Ai, self.cavity.trt
            )
    
    def _save_round_trip_data(self, round_trip: int, output_dir: str = "output"):
        """Save data for a specific round trip.
        
        Args:
            round_trip: The round trip number
            output_dir: Directory path for saving data (default: "output")
        """
        prefix = f"output_roundtrip_{round_trip:04d}"
        self.fields.save_fields(prefix, output_dir)
    
    def get_simulation_info(self) -> dict:
        """Get comprehensive simulation information."""
        return {
            'crystal_name': self.crystal.name,
            'crystal_length_um': self.crystal.Lcr,
            'step_size_um': self.crystal.dz,
            'total_steps': int(self.crystal.Lcr / self.crystal.dz),
            'grid_size': SIZE,
            'has_cavity': self.cavity is not None,
            'cavity_info': self.cavity.get_cavity_info() if self.cavity else None,
            'field_info': self.fields.get_field_info()
        }
    
    def print_simulation_info(self):
        """Print simulation information in formatted output."""
        info = self.get_simulation_info()
        
        print(f"\nSimulation Information:")
        print(f"  Crystal: {info['crystal_name']}")
        print(f"  Crystal length: {info['crystal_length_um']:.1f} μm")
        print(f"  Step size: {info['step_size_um']:.3f} μm")
        print(f"  Total steps: {info['total_steps']}")
        print(f"  Grid size: {info['grid_size']}")
        print(f"  Cavity: {'Yes' if info['has_cavity'] else 'No'}")
        
        if info['cavity_info']:
            print(f"  Cavity length: {info['cavity_info']['cavity_length_um']:.1f} μm")
            print(f"  Round-trip time: {info['cavity_info']['round_trip_time_ps']:.3f} ps")
        
        print(f"  Total power: {info['field_info']['total_power_w']:.3e} W")
        print(f"  Beam waist: {info['field_info']['beam_waist_um']:.1f} μm")
