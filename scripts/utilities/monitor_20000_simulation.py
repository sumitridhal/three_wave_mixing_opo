#!/usr/bin/env python3
"""
Monitor the 20,000 rounds simulation progress.
"""

import os
import time
import subprocess
from pathlib import Path

def check_simulation_progress():
    """Check the progress of the 20,000 rounds simulation."""
    
    # Check if the process is still running
    try:
        result = subprocess.run(['pgrep', '-f', 'comprehensive_20000_rounds_comparison.py'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Simulation is still running...")
            return True
        else:
            print("❌ Simulation process not found")
            return False
    except Exception as e:
        print(f"Error checking process: {e}")
        return False

def check_output_files():
    """Check for output files to estimate progress."""
    
    output_dir = Path("output")
    if not output_dir.exists():
        print("❌ Output directory not found")
        return
    
    # Check for round trip files
    round_trip_files = list(output_dir.glob("output_roundtrip_*.pt"))
    if round_trip_files:
        # Extract round numbers
        round_numbers = []
        for file in round_trip_files:
            try:
                # Extract number from filename like "output_roundtrip_00001.pt"
                number_str = file.stem.split('_')[-1]
                round_numbers.append(int(number_str))
            except:
                continue
        
        if round_numbers:
            max_round = max(round_numbers)
            progress = (max_round / 20000) * 100
            print(f"📊 Progress: {max_round}/20,000 rounds ({progress:.1f}%)")
            
            # Estimate time remaining
            if max_round > 0:
                # Rough estimate: assume 4-5 minutes per 100 rounds
                time_per_100 = 4.5 * 60  # seconds
                remaining_rounds = 20000 - max_round
                remaining_time = (remaining_rounds / 100) * time_per_100
                hours = remaining_time / 3600
                print(f"⏱️  Estimated time remaining: {hours:.1f} hours")
        else:
            print("📊 No round trip files found yet")
    else:
        print("📊 No output files found yet")

def main():
    """Main monitoring function."""
    print("🔍 Monitoring 20,000 rounds simulation...")
    print("=" * 50)
    
    while True:
        print(f"\n🕐 {time.strftime('%H:%M:%S')} - Checking simulation status...")
        
        is_running = check_simulation_progress()
        check_output_files()
        
        if not is_running:
            print("\n🏁 Simulation appears to have completed!")
            break
        
        print("⏳ Waiting 5 minutes before next check...")
        time.sleep(300)  # Wait 5 minutes

if __name__ == "__main__":
    main()
