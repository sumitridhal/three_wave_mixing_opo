#!/usr/bin/env python3
"""
Analyze C++ output data from verify/first folder and compare with Python implementation.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.lib.constants import SIZE, DTYPE, CDTYPE, DEVICE
from src.lib.logger import get_logger, set_verbose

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

def analyze_cpp_evolution(data_dir, field_type='pump', max_rounds=100):
    """Analyze how a field evolves over round trips."""
    logger = get_logger()
    
    # Load data for different round trips
    round_trips = [0, 10, 25, 50, 75, 99]
    data_evolution = {}
    
    for rt in round_trips:
        if rt >= max_rounds:
            continue
            
        real_data = load_cpp_data(data_dir, field_type, rt, 'r')
        imag_data = load_cpp_data(data_dir, field_type, rt, 'i')
        
        if real_data is not None and imag_data is not None:
            complex_data = real_data + 1j * imag_data
            data_evolution[rt] = complex_data
            
            # Calculate statistics
            max_val = np.max(np.abs(complex_data))
            mean_val = np.mean(np.abs(complex_data))
            std_val = np.std(np.abs(complex_data))
            
            logger.info(f"Round {rt:2d}: max={max_val:.6e}, mean={mean_val:.6e}, std={std_val:.6e}")
    
    return data_evolution

def compare_field_amplitudes(data_dir, field_type='pump'):
    """Compare field amplitudes across different round trips."""
    logger = get_logger()
    
    amplitudes = []
    round_trips = []
    
    for rt in range(0, 100, 5):  # Every 5th round trip
        real_data = load_cpp_data(data_dir, field_type, rt, 'r')
        imag_data = load_cpp_data(data_dir, field_type, rt, 'i')
        
        if real_data is not None and imag_data is not None:
            complex_data = real_data + 1j * imag_data
            max_amplitude = np.max(np.abs(complex_data))
            amplitudes.append(max_amplitude)
            round_trips.append(rt)
    
    return round_trips, amplitudes

def analyze_field_distribution(data_dir, field_type='signal', round_trip=0):
    """Analyze the distribution of field values."""
    logger = get_logger()
    
    real_data = load_cpp_data(data_dir, field_type, round_trip, 'r')
    imag_data = load_cpp_data(data_dir, field_type, round_trip, 'i')
    
    if real_data is None or imag_data is None:
        return None
    
    complex_data = real_data + 1j * imag_data
    
    # Calculate statistics
    stats = {
        'real_min': np.min(real_data),
        'real_max': np.max(real_data),
        'real_mean': np.mean(real_data),
        'real_std': np.std(real_data),
        'imag_min': np.min(imag_data),
        'imag_max': np.max(imag_data),
        'imag_mean': np.mean(imag_data),
        'imag_std': np.std(imag_data),
        'abs_min': np.min(np.abs(complex_data)),
        'abs_max': np.max(np.abs(complex_data)),
        'abs_mean': np.mean(np.abs(complex_data)),
        'abs_std': np.std(np.abs(complex_data)),
        'size': len(complex_data)
    }
    
    logger.info(f"Field {field_type} Round {round_trip} Statistics:")
    logger.info(f"  Real: min={stats['real_min']:.6e}, max={stats['real_max']:.6e}, mean={stats['real_mean']:.6e}")
    logger.info(f"  Imag: min={stats['imag_min']:.6e}, max={stats['imag_max']:.6e}, mean={stats['imag_mean']:.6e}")
    logger.info(f"  Abs:  min={stats['abs_min']:.6e}, max={stats['abs_max']:.6e}, mean={stats['abs_mean']:.6e}")
    logger.info(f"  Size: {stats['size']}")
    
    return stats

def plot_field_evolution(data_dir, output_dir="analysis_plots"):
    """Create plots showing field evolution."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot pump field evolution
    round_trips, pump_amplitudes = compare_field_amplitudes(data_dir, 'pump')
    round_trips, signal_amplitudes = compare_field_amplitudes(data_dir, 'signal')
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(round_trips, pump_amplitudes, 'b-', linewidth=2, label='Pump')
    plt.xlabel('Round Trip')
    plt.ylabel('Max Amplitude')
    plt.title('Pump Field Evolution (C++)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(2, 2, 2)
    plt.plot(round_trips, signal_amplitudes, 'r-', linewidth=2, label='Signal')
    plt.xlabel('Round Trip')
    plt.ylabel('Max Amplitude')
    plt.title('Signal Field Evolution (C++)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot field distributions
    pump_stats = analyze_field_distribution(data_dir, 'pump', 0)
    signal_stats = analyze_field_distribution(data_dir, 'signal', 0)
    
    plt.subplot(2, 2, 3)
    plt.bar(['Real', 'Imag', 'Abs'], 
            [pump_stats['real_std'], pump_stats['imag_std'], pump_stats['abs_std']],
            color=['blue', 'green', 'red'], alpha=0.7)
    plt.ylabel('Standard Deviation')
    plt.title('Pump Field Variability (Round 0)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.bar(['Real', 'Imag', 'Abs'], 
            [signal_stats['real_std'], signal_stats['imag_std'], signal_stats['abs_std']],
            color=['blue', 'green', 'red'], alpha=0.7)
    plt.ylabel('Standard Deviation')
    plt.title('Signal Field Variability (Round 0)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cpp_field_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main analysis function."""
    logger = get_logger()
    set_verbose(True)
    
    data_dir = "../verify/first"
    
    if not os.path.exists(data_dir):
        logger.error(f"Data directory {data_dir} not found!")
        return 1
    
    logger.info("🔍 Analyzing C++ output data...")
    logger.info(f"   Data directory: {data_dir}")
    logger.info(f"   Grid size: {SIZE}")
    logger.info("")
    
    # Analyze pump field evolution
    logger.info("📊 Analyzing Pump Field Evolution:")
    pump_evolution = analyze_cpp_evolution(data_dir, 'pump')
    logger.info("")
    
    # Analyze signal field evolution
    logger.info("📊 Analyzing Signal Field Evolution:")
    signal_evolution = analyze_cpp_evolution(data_dir, 'signal')
    logger.info("")
    
    # Analyze field distributions
    logger.info("📊 Analyzing Field Distributions:")
    for field_type in ['pump', 'signal']:
        for round_trip in [0, 25, 50, 99]:
            analyze_field_distribution(data_dir, field_type, round_trip)
        logger.info("")
    
    # Create plots
    logger.info("📈 Creating analysis plots...")
    plot_field_evolution(data_dir)
    
    logger.info("✅ C++ data analysis completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
