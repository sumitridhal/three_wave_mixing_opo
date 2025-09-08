#!/usr/bin/env python3
"""
Test Python simulation for 1000 rounds and compare with C++ verify/first data
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.lib.logger import get_logger
from src.simulator import OPOSimulator

def load_cpp_data(data_dir, field_type, round_trip, component='r'):
    """Load C++ data from a specific file."""
    filename = f"output_{field_type}_{round_trip}_{component}.dat"
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        return None
    
    try:
        data = np.loadtxt(filepath, dtype=np.float64)
        return data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def run_python_1000_rounds():
    """Run Python simulation for 1000 rounds."""
    logger = get_logger()
    
    logger.info("🚀 Running Python simulation for 1000 rounds")
    logger.info("=" * 60)
    
    # Create simulator with C++ parameters
    simulator = OPOSimulator()
    
    # Setup components with C++ parameters
    simulator.setup_crystal(5000.0, 57.0, 7.97, 0.532, 1.064, 1.064)
    simulator.setup_fields(power=6.0, waist=31.0)
    simulator.setup_solver()
    simulator.setup_cavity(Lcav=20000.0, R=0.98)
    
    # Add GDD compensation and saturable absorber like C++
    simulator.cavity.set_gdd(1.0)
    simulator.cavity.set_sat_abs(I_sat=2.5, mod_depth=0.10, q_ns=0.01)
    
    # Get initial field values
    initial_signal_max = simulator.fields.As.abs().max().item()
    initial_pump_max = simulator.fields.Ap.abs().max().item()
    
    logger.info(f"Initial signal max: {initial_signal_max:.6e}")
    logger.info(f"Initial pump max: {initial_pump_max:.6e}")
    
    # Run 1000 rounds
    logger.info("Running 1000 rounds...")
    simulator.solver.run_opo(num_round_trips=1000)
    
    # Get final field values
    final_signal_max = simulator.fields.As.abs().max().item()
    final_pump_max = simulator.fields.Ap.abs().max().item()
    
    logger.info(f"Final signal max: {final_signal_max:.6e}")
    logger.info(f"Final pump max: {final_pump_max:.6e}")
    
    # Calculate amplification
    signal_amplification = final_signal_max / initial_signal_max
    pump_change = final_pump_max / initial_pump_max
    
    logger.info(f"Signal amplification: {signal_amplification:.6e}")
    logger.info(f"Pump change: {pump_change:.6e}")
    
    return simulator, signal_amplification

def compare_with_cpp_verify_first():
    """Compare Python results with C++ verify/first data."""
    logger = get_logger()
    
    logger.info("\n📊 Comparing with C++ verify/first data")
    logger.info("=" * 50)
    
    # Load C++ verify/first data
    cpp_data_dir = "verify/first"
    
    # Find available C++ round trips
    available_cpp_rounds = []
    for i in range(100):
        if (os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat")) and
            os.path.exists(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"))):
            available_cpp_rounds.append(i)
    
    if not available_cpp_rounds:
        logger.error("No C++ data found in verify/first")
        return None
    
    logger.info(f"Found {len(available_cpp_rounds)} C++ round trips: {available_cpp_rounds}")
    
    # Load C++ data for comparison
    cpp_sr = []
    cpp_si = []
    
    for i in available_cpp_rounds:
        try:
            data_r = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_r.dat"), dtype=np.float64)
            data_i = np.loadtxt(os.path.join(cpp_data_dir, f"output_signal_{i}_i.dat"), dtype=np.float64)
            cpp_sr.extend(data_r)
            cpp_si.extend(data_i)
        except Exception as e:
            logger.error(f"Error loading C++ round trip {i}: {e}")
            continue
    
    # Convert to numpy arrays
    cpp_sr = np.array(cpp_sr)
    cpp_si = np.array(cpp_si)
    cpp_signal_field = cpp_sr + 1j * cpp_si
    cpp_intensity = np.abs(cpp_signal_field)**2
    
    logger.info(f"C++ data: {len(cpp_signal_field)} points")
    logger.info(f"C++ signal intensity range: {np.min(cpp_intensity):.2e} to {np.max(cpp_intensity):.2e}")
    
    return cpp_intensity

def create_comparison_plot(python_simulator, cpp_intensity):
    """Create comparison plot between Python and C++ results."""
    logger = get_logger()
    
    logger.info("\n🎨 Creating comparison plot")
    logger.info("=" * 40)
    
    # Get Python signal data
    python_signal = python_simulator.fields.As.detach().cpu().numpy()
    python_intensity = np.abs(python_signal)**2
    
    # Create output directory
    output_dir = "output/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create comparison plot
    plt.figure(figsize=(15, 10))
    
    # Plot both datasets
    plt.plot(cpp_intensity, 'r-', linewidth=1, alpha=0.8, label='C++ (verify/first)')
    plt.plot(python_intensity, 'b-', linewidth=1, alpha=0.8, label='Python (1000 rounds)')
    
    plt.xlabel('Time Index', fontsize=16.5)
    plt.ylabel('Signal Intensity', fontsize=16.5)
    plt.title('Python vs C++ Signal Intensity Comparison (1000 Rounds)', fontsize=18)
    plt.legend(fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.box(True)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.yscale('log')  # Use log scale to better show the range
    
    # Add statistics
    stats_text = f'Comparison Statistics\n'
    stats_text += f'C++ Max: {np.max(cpp_intensity):.2e}\n'
    stats_text += f'Python Max: {np.max(python_intensity):.2e}\n'
    stats_text += f'C++ Min: {np.min(cpp_intensity):.2e}\n'
    stats_text += f'Python Min: {np.min(python_intensity):.2e}\n'
    stats_text += f'C++ Mean: {np.mean(cpp_intensity):.2e}\n'
    stats_text += f'Python Mean: {np.mean(python_intensity):.2e}'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(output_dir, "python_1000_vs_cpp_verify_first.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"✅ Comparison plot saved to: {output_file}")
    
    # Show plot
    plt.show()
    
    return output_file

def main():
    """Main function."""
    logger = get_logger()
    
    logger.info("🚀 Testing Python 1000 rounds vs C++ verify/first data")
    logger.info("This will verify the RK4 fixes are working correctly")
    
    # Run Python simulation
    python_simulator, signal_amplification = run_python_1000_rounds()
    
    # Load C++ data for comparison
    cpp_intensity = compare_with_cpp_verify_first()
    
    if cpp_intensity is not None:
        # Create comparison plot
        plot_file = create_comparison_plot(python_simulator, cpp_intensity)
        
        # Print summary
        logger.info("\n📊 SUMMARY:")
        logger.info("=" * 30)
        logger.info(f"Python signal amplification: {signal_amplification:.6e}")
        logger.info(f"C++ max intensity: {np.max(cpp_intensity):.2e}")
        logger.info(f"Python max intensity: {np.max(np.abs(python_simulator.fields.As.detach().cpu().numpy())**2):.2e}")
        
        if signal_amplification > 1.0:
            logger.info("✅ Python is showing amplification!")
        else:
            logger.warning("⚠️  Python amplification is weak")
        
        logger.info(f"📈 Comparison plot: {plot_file}")
    else:
        logger.error("❌ Could not load C++ data for comparison")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
