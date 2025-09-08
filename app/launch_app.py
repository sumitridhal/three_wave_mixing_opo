#!/usr/bin/env python3
"""
Simple launcher for the OPO Comparison App.
This script provides an easy way to start the Streamlit app.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed."""
    try:
        import streamlit
        import pandas
        import numpy
        import matplotlib
        import torch
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("Please install requirements: pip install -r requirements_streamlit.txt")
        return False

def launch_streamlit():
    """Launch the Streamlit app."""
    print("🚀 Launching OPO Comparison App...")
    print("The app will open in your default web browser.")
    print("If it doesn't open automatically, go to: http://localhost:8501")
    print("Press Ctrl+C to stop the app.")
    print()
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py", 
                       "--server.port", "8501", "--server.address", "localhost"], 
                      check=True)
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error launching app: {e}")
        return False
    
    return True

def main():
    """Main launcher function."""
    print("🔬 OPO Simulation Results Comparison App")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("streamlit_app.py").exists():
        print("❌ streamlit_app.py not found. Please run this script from the app/ directory.")
        return
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Check if data directory exists
    if not Path("data").exists():
        print("⚠️  Warning: data/ directory not found. The app may not work properly.")
        print("Please ensure CSV data files are in the data/ directory.")
    
    # Launch the app
    launch_streamlit()

if __name__ == "__main__":
    main()
