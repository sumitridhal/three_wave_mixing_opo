"""
Numerical solver for the three-wave mixing OPO simulation.

This module implements the Split-Step Fourier Method (SSFM) with
4th order Runge-Kutta (RK4) integration for solving the coupled
nonlinear Schrödinger equations.
"""

import torch
import torch.jit
from typing import Generic, TypeVar, List, Optional, Tuple
from .lib.constants import PI, SIZE, DTYPE, CDTYPE, DEVICE
from .lib.operators import vectorized_fft, vectorized_fft_shift, complex_exp
from .lib.utils import timing_context, validate_simulation_state, get_progress_tracker
from .lib.logger import get_logger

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
        # RK4 coefficients for pump, signal, and idler - Updated for higher precision
        self.k1p = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k2p = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k3p = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k4p = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        
        self.k1s = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k2s = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k3s = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k4s = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        
        self.k1i = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k2i = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k3i = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.k4i = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        
        # Auxiliary arrays for calculations
        self.auxp = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.auxs = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
        self.auxi = torch.zeros(SIZE, dtype=CDTYPE, device=DEVICE)
    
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
        z_tensor = torch.tensor(z, dtype=DTYPE, device=DEVICE)
        phase = (z_tensor * frequency * (1/group_velocity - 1/self.fields.vs) + 
                0.5 * z_tensor * frequency**2 * gvd + 
                z_tensor * frequency**3 * tod / 6)
        
        # Apply phase shift (like C++: separate phase and absorption)
        result = field * torch.exp(1j * phase)
        
        # Apply absorption separately (like C++: * attenp)
        absorption_tensor = torch.tensor(absorption, dtype=DTYPE, device=DEVICE)
        absorption_factor = torch.exp(-z_tensor * absorption_tensor / 2)
        result = result * absorption_factor
        
        # Debug: Check if linear operator is resetting fields to zero
        # if z == 2.0 and field.abs().max() > 0:  # Only for first full dispersion step
        #     print(f"🔍 DEBUG - Linear operator: input_max={field.abs().max():.6e}, output_max={result.abs().max():.6e}")
        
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
        # Convert z to tensor for torch.exp
        z_tensor = torch.tensor(z, dtype=DTYPE, device=DEVICE)
        
        # dAp/dz = iκp·As·Ai·exp(iΔk·z)
        dAp_dz = 1j * κp * self.fields.As * self.fields.Ai * torch.exp(1j * Δk * z_tensor)
        
        # dAs/dz = iκs·Ap·Ai*·exp(-iΔk·z)
        dAs_dz = 1j * κs * self.fields.Ap * torch.conj(self.fields.Ai) * torch.exp(-1j * Δk * z_tensor)
        
        # dAi/dz = iκi·Ap·As*·exp(-iΔk·z)
        dAi_dz = 1j * κi * self.fields.Ap * torch.conj(self.fields.As) * torch.exp(-1j * Δk * z_tensor)
        
        return dAp_dz, dAs_dz, dAi_dz
    
    def _rk4_step(self, z: float, dz: float):
        """
        Perform one RK4 integration step (match C++ implementation exactly).
        
        Args:
            z: Current position [μm]
            dz: Step size [μm]
        """
        # k1 = dAdz(z, A) - match C++ line 469
        k1p, k1s, k1i = self._nonlinear_operator(z)
        self.k1p.copy_(k1p)
        self.k1s.copy_(k1s)
        self.k1i.copy_(k1i)
        
        # k2 = dAdz(z+dz/4, A+k1/2) - match C++ lines 473-475
        self.auxp.copy_(self.fields.Ap + 0.5 * self.k1p)
        self.auxs.copy_(self.fields.As + 0.5 * self.k1s)
        self.auxi.copy_(self.fields.Ai + 0.5 * self.k1i)
        
        k2p, k2s, k2i = self._nonlinear_operator(z + dz/4)
        self.k2p.copy_(k2p)
        self.k2s.copy_(k2s)
        self.k2i.copy_(k2i)
        
        # k3 = dAdz(z+dz/4, A+k2/2) - match C++ lines 479-481
        self.auxp.copy_(self.fields.Ap + 0.5 * self.k2p)
        self.auxs.copy_(self.fields.As + 0.5 * self.k2s)
        self.auxi.copy_(self.fields.Ai + 0.5 * self.k2i)
        
        k3p, k3s, k3i = self._nonlinear_operator(z + dz/4)
        self.k3p.copy_(k3p)
        self.k3s.copy_(k3s)
        self.k3i.copy_(k3i)
        
        # k4 = dAdz(z+dz/2, A+k3) - match C++ lines 485-487
        self.auxp.copy_(self.fields.Ap + self.k3p)
        self.auxs.copy_(self.fields.As + self.k3s)
        self.auxi.copy_(self.fields.Ai + self.k3i)
        
        k4p, k4s, k4i = self._nonlinear_operator(z + dz/2)
        self.k4p.copy_(k4p)
        self.k4s.copy_(k4s)
        self.k4i.copy_(k4i)
        
        # Update fields: A = A + (k1+k2+k3+k4)/6 * dz/2 - match C++ line 491-492
        dz_tensor = torch.tensor(dz, dtype=DTYPE, device=DEVICE)
        
        # Debug logging
        logger = get_logger()
        logger.debug(f"🔍 RK4 step: z={z:.3f}, dz={dz:.3f}")
        logger.debug(f"   Before update - Ap_max={self.fields.Ap.abs().max():.6e}")
        
        # Match C++: A = A + (k1+2*k2+2*k3+k4)*dz/6
        self.fields.Ap.add_((self.k1p + 2*self.k2p + 2*self.k3p + self.k4p) * dz_tensor / 6)
        self.fields.As.add_((self.k1s + 2*self.k2s + 2*self.k3s + self.k4s) * dz_tensor / 6)
        self.fields.Ai.add_((self.k1i + 2*self.k2i + 2*self.k3i + self.k4i) * dz_tensor / 6)
        
        logger.debug(f"   After update - Ap_max={self.fields.Ap.abs().max():.6e}")
    
    def _dispersion_step(self, dz: float, step_count: int = 0):
        """
        Apply dispersion compensation step.
        
        Args:
            dz: Step size [μm]
            step_count: Current step count for debug output
        """
        # Transform to frequency domain
        # if dz == 2.0:  # Only for first full dispersion step
        #     print(f"🔍 DEBUG - Before FFT: Ap_max={self.fields.Ap.abs().max():.6e}")
        
        self.fields.Awp = vectorized_fft(self.fields.Ap, inverse=False)
        self.fields.Aws = vectorized_fft(self.fields.As, inverse=False)
        self.fields.Awi = vectorized_fft(self.fields.Ai, inverse=False)
        
        # Note: PyTorch FFT functions are already properly normalized
        # C++ cuFFT requires manual scaling, but PyTorch handles this automatically
        
        # if dz == 2.0:  # Only for first full dispersion step
        #     print(f"🔍 DEBUG - After FFT: Awp_max={self.fields.Awp.abs().max():.6e}")
        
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
        
        # Transform back to time domain (no scaling needed)
        self.fields.Ap = vectorized_fft(self.fields.Awp, inverse=True)
        self.fields.As = vectorized_fft(self.fields.Aws, inverse=True)
        self.fields.Ai = vectorized_fft(self.fields.Awi, inverse=True)
        
        # Debug: Print field values after dispersion step (reduced output)
        # if dz == 2.0 and step_count < 5:  # Only for first few steps
        #     print(f"🔍 DEBUG - After dispersion step: Ap_max={self.fields.Ap.abs().max():.6e}")
    
    def ssfm(self):
        """
        Execute Split-Step Fourier Method (SSFM).
        
        This method combines linear (dispersion) and nonlinear
        (three-wave mixing) operators using operator splitting.
        Matches C++ implementation: RK4(dz/2) -> Dispersion(dz) -> RK4(dz/2)
        """
        dz = self.crystal.dz
        
        # SSFM: Nonlinear(dz/2) -> Linear(dz) -> Nonlinear(dz/2) [C++ order]
        z = 0.0
        step_count = 0
        while z < self.crystal.Lcr:
            # Nonlinear step (half) - first RK4
            self._rk4_step(z, dz/2)
            
            # Linear step (full) - dispersion
            self._dispersion_step(dz, step_count)
            
            # Nonlinear step (half) - second RK4 (match C++ behavior)
            self._rk4_step(z, dz/2)
            
            z += dz
            step_count += 1
            
            # Safety check to prevent infinite loop
            if step_count > 1000:
                print(f"❌ ERROR: SSFM loop exceeded 1000 steps, breaking")
                break
    
    def run_single_pass(self):
        """Run single pass through the crystal."""
        with timing_context("Single pass simulation"):
            self.ssfm()
    
    def run_opo(self, num_round_trips: Optional[int] = None, save_round_trips: Optional[List[int]] = None):
        """
        Run full OPO simulation with multiple round trips.
        
        Args:
            num_round_trips: Number of round trips to run (default: from constants)
            save_round_trips: List of round trips to save data
        """
        if save_round_trips is None:
            save_round_trips = []
        
        from .lib.constants import NRT
        
        # Use provided number of rounds or default from constants
        if num_round_trips is None:
            num_round_trips = NRT
        
        # Initialize progress tracking
        progress = get_progress_tracker(num_round_trips, "OPO simulation")
        
        with timing_context("OPO simulation"):
            for round_trip in range(num_round_trips):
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
                
                # Save data at specified round trips (BEFORE cw_field, like C++)
                if round_trip in save_round_trips:
                    self._save_round_trip_data(round_trip)
                
                # Repump with continuous wave (AFTER saving, like C++)
                if self.cavity:
                    self.fields.cw_field(self.fields.power)
                
                # Validate simulation state
                if num_round_trips >= 10 and round_trip % (num_round_trips // 10) == 0:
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
