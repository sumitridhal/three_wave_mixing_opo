#!/usr/bin/env python3
"""
Mini Three-Wave Mixing OPO Simulation - MPS Optimized

A simplified version of the OPO simulation optimized for Apple MPS.
This script provides a streamlined interface with essential parameters.
"""

import torch
import torch.mps
import argparse
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulator import OPOSimulator
from src.crystals import MgOsPPLT
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE, NRT
from src.lib.logger import get_logger, set_verbose


def setup_mps_device() -> torch.device:
    """Setup MPS device with optimizations."""
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f"✅ MPS GPU acceleration enabled")
        
        # Enable MPS optimizations
        torch.backends.mps.enable_fallback_to_cpu = False
        torch.mps.set_per_process_memory_fraction(0.8)
        
        return device
    else:
        print("⚠️  MPS not available, falling back to CPU")
        return torch.device('cpu')


def save_data_cpp_format(fields, rounds: int, verbose: bool):
    """Save data in C++ compatible .dat format with 20 decimal precision."""
    if verbose:
        print(f"💾 Saving data in C++ compatible format...")
    
    # Convert tensors to numpy for saving
    Ap = fields.Ap.cpu().numpy()
    As = fields.As.cpu().numpy()
    Ai = fields.Ai.cpu().numpy()
    t = fields.t.cpu().numpy()
    
    # Create output directory
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save pump field (real and imaginary parts)
    with open(os.path.join(output_dir, f"output_pump_{rounds-1}_r.dat"), 'w') as f:
        for i in range(len(Ap)):
            f.write(f"{np.real(Ap[i]):.20e}\n")
    
    with open(os.path.join(output_dir, f"output_pump_{rounds-1}_i.dat"), 'w') as f:
        for i in range(len(Ap)):
            f.write(f"{np.imag(Ap[i]):.20e}\n")
    
    # Save signal field (real and imaginary parts)
    with open(os.path.join(output_dir, f"output_signal_{rounds-1}_r.dat"), 'w') as f:
        for i in range(len(As)):
            f.write(f"{np.real(As[i]):.20e}\n")
    
    with open(os.path.join(output_dir, f"output_signal_{rounds-1}_i.dat"), 'w') as f:
        for i in range(len(As)):
            f.write(f"{np.imag(As[i]):.20e}\n")
    
    # Save idler field (real and imaginary parts)
    with open(os.path.join(output_dir, f"output_idler_{rounds-1}_r.dat"), 'w') as f:
        for i in range(len(Ai)):
            f.write(f"{np.real(Ai[i]):.20e}\n")
    
    with open(os.path.join(output_dir, f"output_idler_{rounds-1}_i.dat"), 'w') as f:
        for i in range(len(Ai)):
            f.write(f"{np.imag(Ai[i]):.20e}\n")
    
    # Save time vector
    with open(os.path.join(output_dir, f"output_time_{rounds-1}.dat"), 'w') as f:
        for i in range(len(t)):
            f.write(f"{t[i]:.20e}\n")
    
    if verbose:
        print(f"✅ Data saved with 20 decimal precision:")
        print(f"   Pump: output_pump_{rounds-1}_r.dat, output_pump_{rounds-1}_i.dat")
        print(f"   Signal: output_signal_{rounds-1}_r.dat, output_signal_{rounds-1}_i.dat")
        print(f"   Idler: output_idler_{rounds-1}_r.dat, output_idler_{rounds-1}_i.dat")
        print(f"   Time: output_time_{rounds-1}.dat")


def plot_simulation_results(fields, rounds: int, verbose: bool):
    """Plot the simulation results."""
    if verbose:
        print(f"📊 Creating plots...")
    
    # Convert tensors to numpy for plotting
    t = fields.t.cpu().numpy()
    Ap = fields.Ap.cpu().numpy()
    As = fields.As.cpu().numpy()
    Ai = fields.Ai.cpu().numpy()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'OPO Simulation Results - {rounds} Round Trips', fontsize=16)
    
    # Plot 1: Time domain intensities
    axes[0, 0].plot(t, np.abs(Ap)**2, 'r-', label='Pump', linewidth=2)
    axes[0, 0].plot(t, np.abs(As)**2, 'g-', label='Signal', linewidth=2)
    axes[0, 0].plot(t, np.abs(Ai)**2, 'b-', label='Idler', linewidth=2)
    axes[0, 0].set_xlabel('Time [ps]')
    axes[0, 0].set_ylabel('Intensity [W/μm²]')
    axes[0, 0].set_title('Field Intensities vs Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Time domain phases
    axes[0, 1].plot(t, np.angle(Ap), 'r-', label='Pump', linewidth=2)
    axes[0, 1].plot(t, np.angle(As), 'g-', label='Signal', linewidth=2)
    axes[0, 1].plot(t, np.angle(Ai), 'b-', label='Idler', linewidth=2)
    axes[0, 1].set_xlabel('Time [ps]')
    axes[0, 1].set_ylabel('Phase [rad]')
    axes[0, 1].set_title('Field Phases vs Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Real parts
    axes[0, 2].plot(t, np.real(Ap), 'r-', label='Pump', linewidth=2)
    axes[0, 2].plot(t, np.real(As), 'g-', label='Signal', linewidth=2)
    axes[0, 2].plot(t, np.real(Ai), 'b-', label='Idler', linewidth=2)
    axes[0, 2].set_xlabel('Time [ps]')
    axes[0, 2].set_ylabel('Real Amplitude [V/μm]')
    axes[0, 2].set_title('Real Parts vs Time')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Imaginary parts
    axes[1, 0].plot(t, np.imag(Ap), 'r-', label='Pump', linewidth=2)
    axes[1, 0].plot(t, np.imag(As), 'g-', label='Signal', linewidth=2)
    axes[1, 0].plot(t, np.imag(Ai), 'b-', label='Idler', linewidth=2)
    axes[1, 0].set_xlabel('Time [ps]')
    axes[1, 0].set_ylabel('Imaginary Amplitude [V/μm]')
    axes[1, 0].set_title('Imaginary Parts vs Time')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Power spectrum (FFT of field intensities)
    # Calculate time step
    dt = t[1] - t[0]  # Time step in ps
    
    # FFT of field intensities (more physical than field amplitudes)
    I_ap = np.abs(Ap)**2
    I_as = np.abs(As)**2
    I_ai = np.abs(Ai)**2
    
    fft_I_ap = np.fft.fft(I_ap)
    fft_I_as = np.fft.fft(I_as)
    fft_I_ai = np.fft.fft(I_ai)
    
    # Frequency array
    freqs = np.fft.fftfreq(len(t), dt)  # Frequency in THz
    
    # Only plot positive frequencies and exclude DC component
    pos_mask = (freqs > 0) & (freqs <= 50)  # Limit to 0-50 THz
    pos_freqs = freqs[pos_mask]
    
    # Plot power spectrum (magnitude squared of FFT)
    axes[1, 1].plot(pos_freqs, np.abs(fft_I_ap[pos_mask])**2, 'r-', label='Pump', linewidth=2)
    axes[1, 1].plot(pos_freqs, np.abs(fft_I_as[pos_mask])**2, 'g-', label='Signal', linewidth=2)
    axes[1, 1].plot(pos_freqs, np.abs(fft_I_ai[pos_mask])**2, 'b-', label='Idler', linewidth=2)
    axes[1, 1].set_xlabel('Frequency [THz]')
    axes[1, 1].set_ylabel('Power Spectrum [a.u.]')
    axes[1, 1].set_title('Power Spectrum (Intensity FFT)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')  # Log scale to see variations better
    
    # Plot 6: Field statistics
    stats_text = f"""
Field Statistics:
Pump Peak: {np.max(np.abs(Ap)**2):.2e} W/μm²
Signal Peak: {np.max(np.abs(As)**2):.2e} W/μm²
Idler Peak: {np.max(np.abs(Ai)**2):.2e} W/μm²

Total Power: {fields.get_total_power():.2e} W
Pump Wavelength: {fields.lp:.3f} μm
Signal Wavelength: {fields.ls:.3f} μm
Idler Wavelength: {fields.li:.3f} μm

Round Trips: {rounds}
    """
    axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes, 
                    fontsize=10, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    axes[1, 2].set_title('Simulation Statistics')
    
    # Adjust layout and show plot
    plt.tight_layout()
    
    if verbose:
        print(f"📈 Displaying plots...")
    
    plt.show()
    
    if verbose:
        print(f"✅ Plots displayed successfully!")


def run_simulation_with_verbose_output(solver, fields, rounds: int):
    """Run simulation with verbose output showing real/imaginary values after each round."""
    from src.lib.constants import NRT
    
    print(f"🔄 Running simulation with verbose output...")
    print(f"   Showing real/imaginary values after each round")
    print()
    
    for round_trip in range(rounds):
        # Debug: Print field values BEFORE SSFM
        if round_trip == 0:
            print(f"🔍 DEBUG - Fields BEFORE SSFM (Round {round_trip + 1}):")
            Ap_before = fields.Ap.cpu().numpy()
            As_before = fields.As.cpu().numpy()
            Ai_before = fields.Ai.cpu().numpy()
            print(f"   Pump Peak:  Real={Ap_before.real.max():.6e}, Imag={Ap_before.imag.max():.6e}")
            print(f"   Signal Peak: Real={As_before.real.max():.6e}, Imag={As_before.imag.max():.6e}")
            print(f"   Idler Peak:  Real={Ai_before.real.max():.6e}, Imag={Ai_before.imag.max():.6e}")
            print(f"   Coupling coeffs: kp={fields.kp:.6e}, ks={fields.ks:.6e}, ki={fields.ki:.6e}")
            print(f"   Phase mismatch: dk={fields.dk:.6e}")
            print()
        
        # Run SSFM through crystal
        solver.ssfm()
        
        # Debug: Print field values AFTER SSFM
        if round_trip == 0:
            print(f"🔍 DEBUG - Fields AFTER SSFM (Round {round_trip + 1}):")
            Ap_after = fields.Ap.cpu().numpy()
            As_after = fields.As.cpu().numpy()
            Ai_after = fields.Ai.cpu().numpy()
            print(f"   Pump Peak:  Real={Ap_after.real.max():.6e}, Imag={Ap_after.imag.max():.6e}")
            print(f"   Signal Peak: Real={As_after.real.max():.6e}, Imag={As_after.imag.max():.6e}")
            print(f"   Idler Peak:  Real={Ai_after.real.max():.6e}, Imag={Ai_after.imag.max():.6e}")
            print()
        
        # Apply intracavity elements
        if solver.cavity:
            solver._apply_intracavity_elements()
            
            # Apply boundary conditions for resonant fields
            if fields.res_fields[1]:  # Signal resonant
                fields.As = solver.cavity.apply_reflectivity(fields.As)
            if fields.res_fields[2]:  # Idler resonant
                fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
        
        # Print field values after each round (BEFORE cw_field, like C++)
        print(f"📊 Round Trip {round_trip + 1}/{rounds}:")
        
        # Get field values (convert to numpy for easier handling)
        Ap = fields.Ap.cpu().numpy()
        As = fields.As.cpu().numpy()
        Ai = fields.Ai.cpu().numpy()
        
        # Print peak values
        pump_peak_real = np.max(np.real(Ap))
        pump_peak_imag = np.max(np.imag(Ap))
        signal_peak_real = np.max(np.real(As))
        signal_peak_imag = np.max(np.imag(As))
        idler_peak_real = np.max(np.real(Ai))
        idler_peak_imag = np.max(np.imag(Ai))
        
        print(f"   Pump Peak:  Real={pump_peak_real:.6e}, Imag={pump_peak_imag:.6e}")
        print(f"   Signal Peak: Real={signal_peak_real:.6e}, Imag={signal_peak_imag:.6e}")
        print(f"   Idler Peak:  Real={idler_peak_real:.6e}, Imag={idler_peak_imag:.6e}")
        
        # Print mean values
        pump_mean_real = np.mean(np.real(Ap))
        pump_mean_imag = np.mean(np.imag(Ap))
        signal_mean_real = np.mean(np.real(As))
        signal_mean_imag = np.mean(np.imag(As))
        idler_mean_real = np.mean(np.real(Ai))
        idler_mean_imag = np.mean(np.imag(Ai))
        
        print(f"   Pump Mean:   Real={pump_mean_real:.6e}, Imag={pump_mean_imag:.6e}")
        print(f"   Signal Mean: Real={signal_mean_real:.6e}, Imag={signal_mean_imag:.6e}")
        print(f"   Idler Mean:  Real={idler_mean_real:.6e}, Imag={idler_mean_imag:.6e}")
        
        # Print total power
        total_power = fields.get_total_power()
        print(f"   Total Power: {total_power:.6e} W")
        print()
        
        # Repump with continuous wave (AFTER printing, like C++)
        if solver.cavity:
            fields.cw_field(fields.power)
        
        # Validate simulation state
        if round_trip % max(1, rounds // 10) == 0:
            from src.lib.utils import validate_simulation_state
            if not validate_simulation_state(fields.Ap, fields.As, fields.Ai, round_trip):
                print(f"❌ Simulation failed at round trip {round_trip}")
                break


def run_simulation(rounds: int, power: float, waist: float, fwhm: float, 
                  save_interval: int, verbose: bool) -> int:
    """Run the OPO simulation with specified parameters."""
    
    if verbose:
        print(f"🚀 Starting OPO Simulation")
        print(f"   Rounds: {rounds}")
        print(f"   Power: {power} W")
        print(f"   Waist: {waist} μm")
        print(f"   FWHM: {fwhm} ps")
        print(f"   Save interval: {save_interval}")
        print(f"   Device: {DEVICE}")
        print()
    
    try:
        # Setup device
        device = setup_mps_device()
        
        # Create simulator
        simulator = OPOSimulator(crystal_type="MgOsPPLT")
        
        # Setup crystal
        crystal = simulator.setup_crystal(
            Lcr=1000.0,  # 1mm crystal
            T=150.0,  # 150°C
            Lambda=31.0,  # 31μm period
            lp=1.064,  # 1064nm pump
            ls=1.55,   # 1550nm signal
            li=3.2     # 3200nm idler
        )
        
        if verbose:
            print(f"📊 Crystal: {crystal.name}")
            print(f"   Length: {crystal.Lcr:.1f} μm")
            print(f"   Temperature: {crystal.T:.1f}°C")
            print(f"   Period: {crystal.Lambda:.1f} μm")
            print()
        
        # Setup fields
        fields = simulator.setup_fields(power=power, waist=waist)
        
        if verbose:
            print(f"🔬 Simulator initialized")
            print(f"   Pump: {fields.lp:.3f} μm")
            print(f"   Signal: {fields.ls:.3f} μm")
            print(f"   Idler: {fields.li:.3f} μm")
            print()
        
        # Initialize fields
        fields.gaussian_field(power=power, fwhm=fwhm)
        fields.initialize_signal_idler()
        
        if verbose:
            print(f"⚡ Fields initialized with Gaussian pulse")
            print(f"   Total power: {fields.get_total_power():.3e} W")
            print()
        
        # Setup cavity (like C++ version)
        cavity = simulator.setup_cavity(
            Lcav=20000.0,  # 20mm cavity length (like C++)
            R=0.98,        # 98% reflectivity (like C++)
            gdd_factor=1.0,  # 100% GDD compensation (like C++)
            sat_abs={      # Saturable absorber parameters (like C++)
                'I_sat': 2.5,
                'mod_depth': 0.10,
                'q_ns': 0.01
            }
        )
        
        # Setup solver with cavity
        solver = simulator.setup_solver()
        
        # Run simulation
        if verbose:
            print(f"🔄 Running simulation for {rounds} round trips...")
            print(f"   No data saving (plotting results instead)")
            print()
        
        # Run the simulation without saving data, but with verbose output
        if verbose:
            run_simulation_with_verbose_output(solver, fields, rounds)
        else:
            solver.run_opo(num_round_trips=rounds, save_round_trips=[])
        
        if verbose:
            print(f"✅ Simulation completed successfully!")
            print(f"   Generating plots...")
            print()
        
        # Save data in C++ compatible format
        save_data_cpp_format(fields, rounds, verbose)
        
        # Plot the results
        plot_simulation_results(fields, rounds, verbose)
        
        return 0
        
    except Exception as e:
        print(f"❌ Simulation failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return 1


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Mini Three-Wave Mixing OPO Simulation - MPS Optimized",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mini-mps.py --rounds 1000
  python mini-mps.py --rounds 5000 --power 10 --verbose
  python mini-mps.py --rounds 2000 --waist 25 --fwhm 2.0
  python mini-mps.py --rounds 10000 --save-interval 500 --verbose
        """
    )
    
    parser.add_argument(
        '--rounds', '-r',
        type=int,
        default=10000,
        help='Number of round trips (default: 10000)'
    )
    
    parser.add_argument(
        '--power', '-p',
        type=float,
        default=6.0,
        help='Input power in watts (default: 6.0)'
    )
    
    parser.add_argument(
        '--waist', '-w',
        type=float,
        default=31.0,
        help='Beam waist radius in micrometers (default: 31.0)'
    )
    
    parser.add_argument(
        '--fwhm', '-f',
        type=float,
        default=1.0,
        help='Pulse FWHM in picoseconds (default: 1.0)'
    )
    
    parser.add_argument(
        '--save-interval', '-s',
        type=int,
        default=100,
        help='Data save interval in round trips (default: 100)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Setup logger
    logger = get_logger()
    set_verbose(args.verbose)
    
    # Validate arguments
    if args.rounds <= 0:
        logger.error("❌ Error: --rounds must be positive")
        return 1
    
    if args.power <= 0:
        logger.error("❌ Error: --power must be positive")
        return 1
    
    if args.waist <= 0:
        logger.error("❌ Error: --waist must be positive")
        return 1
    
    if args.fwhm <= 0:
        logger.error("❌ Error: --fwhm must be positive")
        return 1
    
    if args.save_interval <= 0:
        logger.error("❌ Error: --save-interval must be positive")
        return 1
    
    # Run simulation
    return run_simulation(
        rounds=args.rounds,
        power=args.power,
        waist=args.waist,
        fwhm=args.fwhm,
        save_interval=args.save_interval,
        verbose=args.verbose
    )


if __name__ == "__main__":
    sys.exit(main())
