#!/usr/bin/env python3
"""
Run Python simulation for 10,000 iterations and plot using time_plot.m logic
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.simulator import OPOSimulator
from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

def run_python_10000_simulation_and_plot():
    """Run Python simulation for 10,000 iterations and plot using time_plot.m logic."""
    logger = get_logger()
    set_verbose(False)  # Disable verbose for faster execution
    
    # Parameters from time_plot.m
    trt = 85.6226e-12  # Round trip time in seconds
    SIZE = 2**14  # Grid size
    dt = trt / SIZE  # Time step
    
    logger.info("🚀 Running Python simulation for 10,000 iterations")
    logger.info("This will take a significant amount of time...")
    logger.info("=" * 60)
    
    # Setup simulator with C++ parameters
    simulator = OPOSimulator()
    
    # Setup crystal - MATCH C++ PARAMETERS
    crystal = simulator.setup_crystal(
        Lcr=5000.0,  # 5mm crystal length (C++: 5.0e3f)
        T=57.0,      # 57°C temperature (C++: 57.0f)
        Lambda=7.97, # 7.97μm period (C++: 7.97f)
        lp=0.532,    # Pump wavelength (C++: 0.532)
        ls=1.064,    # Signal wavelength (C++: 1.064)
        li=1.064     # Idler wavelength (C++: ls*lp/(ls-lp) ≈ 1.064)
    )
    
    # Setup fields
    fields = simulator.setup_fields(
        power=6.0,   # 6W input power
        waist=31.0,  # 31μm beam waist
        fwhm=1.0     # 1ps FWHM
    )
    
    # Setup cavity
    cavity = simulator.setup_cavity(
        Lcav=20000.0,  # 20mm cavity length
        R=0.98,        # 98% reflectivity
        gdd_factor=1.0,  # 100% GDD compensation
        sat_abs={      # Saturable absorber parameters
            'I_sat': 2.5,
            'mod_depth': 0.10,
            'q_ns': 0.01
        }
    )
    
    # Setup solver
    solver = simulator.setup_solver()
    
    logger.info("🔄 Running Python simulation for 10,000 round trips...")
    logger.info("This will take several hours...")
    
    # Initialize arrays like MATLAB: sr = []; si = [];
    sr = []
    si = []
    
    # Run simulation with data collection
    for round_trip in range(10000):
        if round_trip % 100 == 0:
            logger.info(f"  Round trip {round_trip + 1}/10000")
        
        # Run SSFM through crystal
        solver.ssfm()
        
        # Apply cavity effects
        if solver.cavity:
            # Apply intracavity elements
            if solver.cavity.gdd:
                fields.As = solver.cavity.apply_gdd_compensation(fields.As, fields.w)
                fields.Ai = solver.cavity.apply_gdd_compensation(fields.Ai, fields.w)
            
            if solver.cavity.satabs:
                fields.As = solver.cavity.apply_saturable_absorber(fields.As, solver.cavity.trt)
                fields.Ai = solver.cavity.apply_saturable_absorber(fields.Ai, solver.cavity.trt)
            
            # Apply boundary conditions for resonant fields
            if fields.res_fields[1]:  # Signal resonant
                fields.As = solver.cavity.apply_reflectivity(fields.As)
            if fields.res_fields[2]:  # Idler resonant
                fields.Ai = solver.cavity.apply_reflectivity(fields.Ai)
        
        # Store signal field data (like MATLAB appends to sr and si)
        signal_real = fields.As.real.detach().cpu().numpy()
        signal_imag = fields.As.imag.detach().cpu().numpy()
        
        # Append like MATLAB: sr = [sr; data1]; si = [si; data2];
        sr.extend(signal_real)
        si.extend(signal_imag)
        
        # Repump with continuous wave
        if solver.cavity:
            fields.cw_field(fields.power)
    
    logger.info("✅ Python simulation completed!")
    
    # Convert to numpy arrays
    sr = np.array(sr)
    si = np.array(si)
    
    logger.info(f"Total data points collected: {len(sr)}")
    logger.info(f"sr shape: {sr.shape}, si shape: {si.shape}")
    
    # Create complex signal field like MATLAB: signal_field = sr + 1i*si;
    signal_field = sr + 1j * si
    
    # Calculate parameters like MATLAB
    a = len(signal_field)  # a = length(signal_field);
    intensity = np.abs(signal_field)**2  # intensity = abs(signal_field).^2;
    time = np.arange(a) * dt  # time = 0:dt:a*dt-dt;
    
    logger.info(f"Signal field length: {a}")
    logger.info(f"Time step: {dt:.2e} s")
    logger.info(f"Total time: {time[-1]:.2e} s")
    logger.info(f"Signal intensity range: {np.min(intensity):.2e} to {np.max(intensity):.2e}")
    
    # Create the plot exactly like MATLAB
    plt.figure(figsize=(15, 10))
    
    # Plot like MATLAB: plot(time/10^(-12),intensity,'LineWidth',1);
    plt.plot(time / 1e-12, intensity, 'b-', linewidth=1)
    
    # Set labels exactly like MATLAB
    plt.xlabel('Time (ps)', fontsize=16.5)
    plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
    plt.title('Signal Intensity vs Time (Python Simulation - 10,000 Round Trips)', fontsize=18)
    
    # Add grid and box like MATLAB: box on; grid on;
    plt.grid(True, alpha=0.3)
    plt.box(True)
    
    # Set font size for tick labels
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add statistics
    stats_text = f'Python Simulation: 10,000 Round Trips\n'
    stats_text += f'Total Data Points: {a:,}\n'
    stats_text += f'Max Intensity: {np.max(intensity):.2e}\n'
    stats_text += f'Mean Intensity: {np.mean(intensity):.2e}\n'
    stats_text += f'Time Range: {time[0]/1e-12:.2f} - {time[-1]/1e-12:.2f} ps'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "python_simulation_10000_rounds_combined.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    
    logger.info(f"✅ Python simulation plot saved to: {output_file}")
    
    # Show the plot
    plt.show()
    
    # Also create a comparison plot with C++ reference data
    logger.info("📊 Creating comparison plot with C++ reference data...")
    
    # Load C++ verify/last data for comparison
    cpp_data_dir = "verify/last"
    cpp_sr = []
    cpp_si = []
    
    # Find available C++ round trips
    available_cpp_rounds = []
    for i in range(10000):
        if (os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"))):
            available_cpp_rounds.append(i)
    
    if available_cpp_rounds:
        logger.info(f"Found {len(available_cpp_rounds)} C++ round trips for comparison")
        
        # Load C++ data
        for i in available_cpp_rounds:
            try:
                data_r = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat"), dtype=np.float64)
                data_i = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"), dtype=np.float64)
                cpp_sr.extend(data_r)
                cpp_si.extend(data_i)
            except Exception as e:
                logger.error(f"Error loading C++ round trip {i}: {e}")
                continue
        
        # Create C++ complex field
        cpp_sr = np.array(cpp_sr)
        cpp_si = np.array(cpp_si)
        cpp_signal_field = cpp_sr + 1j * cpp_si
        cpp_intensity = np.abs(cpp_signal_field)**2
        cpp_time = np.arange(len(cpp_signal_field)) * dt
        
        # Create comparison plot
        plt.figure(figsize=(15, 10))
        
        # Plot both Python and C++ data
        plt.plot(time / 1e-12, intensity, 'b-', linewidth=1, label='Python (10,000 rounds)', alpha=0.8)
        plt.plot(cpp_time / 1e-12, cpp_intensity, 'r-', linewidth=1, label='C++ (verify/last)', alpha=0.8)
        
        plt.xlabel('Time (ps)', fontsize=16.5)
        plt.ylabel('Normalized Signal Intensity', fontsize=16.5)
        plt.title('Python vs C++ Signal Intensity Comparison (10,000 Round Trips)', fontsize=18)
        plt.legend(fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.box(True)
        plt.tick_params(axis='both', which='major', labelsize=14)
        
        # Add comparison statistics
        comparison_text = f'Python Max: {np.max(intensity):.2e}\n'
        comparison_text += f'C++ Max: {np.max(cpp_intensity):.2e}\n'
        comparison_text += f'Python Mean: {np.mean(intensity):.2e}\n'
        comparison_text += f'C++ Mean: {np.mean(cpp_intensity):.2e}'
        
        plt.text(0.02, 0.98, comparison_text, transform=plt.gca().transAxes, 
                 verticalalignment='top', fontsize=12, 
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.tight_layout()
        
        # Save the comparison plot
        comparison_output_file = os.path.join(output_dir, "python_vs_cpp_10000_rounds_comparison.png")
        plt.savefig(comparison_output_file, dpi=300, bbox_inches='tight')
        
        logger.info(f"✅ Comparison plot saved to: {comparison_output_file}")
        
        # Show the comparison plot
        plt.show()
    
    return 0

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Starting Python simulation for 10,000 iterations")
    logger.info("This will take several hours to complete...")
    logger.info("Using time_plot.m logic for plotting")
    
    return run_python_10000_simulation_and_plot()

if __name__ == "__main__":
    sys.exit(main())
