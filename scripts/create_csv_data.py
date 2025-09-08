#!/usr/bin/env python3
"""
Create CSV files for C++ and Python OPO simulation data.
Exports data in a format suitable for the Streamlit app.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def load_cpp_data(data_dir, data_type="first"):
    """Load C++ data from verify directory."""
    if data_type == "first":
        data_dir = Path("verify/first")
    else:
        data_dir = Path("verify/last")
    
    if not data_dir.exists():
        print(f"❌ C++ {data_type} data directory {data_dir} not found!")
        return None
    
    # Load signal data
    signal_r_files = sorted(data_dir.glob("*signal*_r.dat"))
    signal_i_files = sorted(data_dir.glob("*signal*_i.dat"))
    
    if not signal_r_files or not signal_i_files:
        print(f"❌ No signal data files found in {data_dir}")
        return None
    
    print(f"📁 Found {len(signal_r_files)} C++ {data_type} signal files")
    
    # Load all available rounds
    cpp_signal_data = []
    for i in range(len(signal_r_files)):
        try:
            real_data = np.loadtxt(signal_r_files[i])
            imag_data = np.loadtxt(signal_i_files[i])
            complex_data = real_data + 1j * imag_data
            cpp_signal_data.append(complex_data)
        except Exception as e:
            print(f"⚠️  Could not load {data_type} file {i}: {e}")
            continue
    
    return np.array(cpp_signal_data)

def load_python_data(start_round, end_round):
    """Load Python data for specified round range."""
    output_dir = Path("output")
    
    if not output_dir.exists():
        print("❌ Python output directory not found!")
        return None
    
    # Find available round files
    round_files = list(output_dir.glob("output_roundtrip_*_signal_real.pt"))
    if not round_files:
        print("❌ No Python output files found!")
        return None
    
    # Extract round numbers
    available_rounds = []
    for file in round_files:
        try:
            # Extract round number from filename like "output_roundtrip_00001_signal_real.pt"
            filename = file.name
            if 'output_roundtrip_' in filename and '_signal_real.pt' in filename:
                number_str = filename.replace('output_roundtrip_', '').replace('_signal_real.pt', '')
                available_rounds.append(int(number_str))
        except:
            continue
    
    available_rounds = sorted(available_rounds)
    print(f"📁 Available Python rounds: {min(available_rounds)} to {max(available_rounds)}")
    
    # Filter rounds in requested range
    requested_rounds = [r for r in available_rounds if start_round <= r <= end_round]
    
    if not requested_rounds:
        print(f"❌ No Python data found for rounds {start_round}-{end_round}")
        return None
    
    # Load data for requested rounds
    python_data = []
    for round_num in requested_rounds:
        try:
            real_file = output_dir / f"output_roundtrip_{round_num:05d}_signal_real.pt"
            imag_file = output_dir / f"output_roundtrip_{round_num:05d}_signal_imag.pt"
            
            if real_file.exists() and imag_file.exists():
                real_data = torch.load(real_file).cpu().numpy()
                imag_data = torch.load(imag_file).cpu().numpy()
                complex_data = real_data + 1j * imag_data
                python_data.append(complex_data)
            else:
                print(f"⚠️  Missing files for round {round_num}")
        except Exception as e:
            print(f"⚠️  Could not load Python round {round_num}: {e}")
    
    return np.array(python_data), requested_rounds

def create_csv_from_data(data, rounds, data_type, output_dir):
    """Create CSV files from simulation data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📊 Creating CSV files for {data_type} data...")
    print(f"   Data shape: {data.shape}")
    print(f"   Rounds: {len(rounds)}")
    
    # Create comprehensive CSV with all data
    csv_data = []
    
    for i, round_num in enumerate(rounds):
        round_data = data[i]
        
        # Calculate intensity and phase
        intensity = np.abs(round_data)**2
        phase = np.angle(round_data)
        real_part = np.real(round_data)
        imag_part = np.imag(round_data)
        
        # Create DataFrame for this round
        df_round = pd.DataFrame({
            'round': round_num,
            'time_point': range(len(round_data)),
            'real_part': real_part,
            'imag_part': imag_part,
            'intensity': intensity,
            'phase': phase,
            'magnitude': np.abs(round_data)
        })
        
        csv_data.append(df_round)
    
    # Combine all rounds
    combined_df = pd.concat(csv_data, ignore_index=True)
    
    # Save comprehensive CSV
    csv_file = output_dir / f"{data_type}_comprehensive.csv"
    combined_df.to_csv(csv_file, index=False)
    print(f"✅ Saved comprehensive CSV: {csv_file}")
    
    # Create summary statistics CSV
    summary_data = []
    for i, round_num in enumerate(rounds):
        round_data = data[i]
        intensity = np.abs(round_data)**2
        
        summary_data.append({
            'round': round_num,
            'max_intensity': np.max(intensity),
            'mean_intensity': np.mean(intensity),
            'std_intensity': np.std(intensity),
            'min_intensity': np.min(intensity),
            'total_energy': np.sum(intensity),
            'max_magnitude': np.max(np.abs(round_data)),
            'mean_magnitude': np.mean(np.abs(round_data))
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = output_dir / f"{data_type}_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    print(f"✅ Saved summary CSV: {summary_file}")
    
    # Create final round detailed CSV
    final_round = data[-1]
    final_intensity = np.abs(final_round)**2
    final_phase = np.angle(final_round)
    
    final_df = pd.DataFrame({
        'time_point': range(len(final_round)),
        'real_part': np.real(final_round),
        'imag_part': np.imag(final_round),
        'intensity': final_intensity,
        'phase': final_phase,
        'magnitude': np.abs(final_round)
    })
    
    final_file = output_dir / f"{data_type}_final_round.csv"
    final_df.to_csv(final_file, index=False)
    print(f"✅ Saved final round CSV: {final_file}")
    
    return csv_file, summary_file, final_file

def main():
    parser = argparse.ArgumentParser(description='Create CSV files for OPO simulation data')
    parser.add_argument('--output-dir', default='app/data', help='Output directory for CSV files')
    args = parser.parse_args()
    
    print("🔬 Creating CSV files for OPO simulation data")
    print("=" * 50)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. C++ First data (verify/first)
    print("\n📁 Loading C++ first data...")
    cpp_first_data = load_cpp_data("verify", "first")
    if cpp_first_data is not None:
        first_rounds = list(range(cpp_first_data.shape[0]))
        create_csv_from_data(cpp_first_data, first_rounds, "cpp_first", output_dir)
    
    # 2. C++ Last data (verify/last)
    print("\n📁 Loading C++ last data...")
    cpp_last_data = load_cpp_data("verify", "last")
    if cpp_last_data is not None:
        last_rounds = list(range(cpp_last_data.shape[0]))
        create_csv_from_data(cpp_last_data, last_rounds, "cpp_last", output_dir)
    
    # 3. Python first 1000 rounds
    print("\n📁 Loading Python first 1000 rounds...")
    python_first_1000 = load_python_data(0, 999)
    if python_first_1000 is not None:
        python_data, rounds = python_first_1000
        create_csv_from_data(python_data, rounds, "python_first_1000", output_dir)
    
    # 4. Python mid 9000-10000 rounds
    print("\n📁 Loading Python mid 9000-10000 rounds...")
    python_mid_9000_10000 = load_python_data(9000, 9999)
    if python_mid_9000_10000 is not None:
        python_data, rounds = python_mid_9000_10000
        create_csv_from_data(python_data, rounds, "python_mid_9000_10000", output_dir)
    
    # 5. Python last 19000-20000 rounds
    print("\n📁 Loading Python last 19000-20000 rounds...")
    python_last_19000_20000 = load_python_data(19000, 19999)
    if python_last_19000_20000 is not None:
        python_data, rounds = python_last_19000_20000
        create_csv_from_data(python_data, rounds, "python_last_19000_20000", output_dir)
    
    print("\n🎉 CSV file creation completed!")
    print(f"📁 Output directory: {output_dir.absolute()}")
    
    # List created files
    print("\n📋 Created files:")
    for file in sorted(output_dir.glob("*.csv")):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"   {file.name} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    main()
