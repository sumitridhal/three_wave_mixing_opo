#!/bin/bash

# Streamlit OPO Comparison App Launcher
# This script launches the Streamlit app for comparing C++ and Python OPO simulation results

echo "🔬 Starting OPO Simulation Results Comparison App..."
echo "=================================================="

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit is not installed. Installing requirements..."
    pip install -r requirements_streamlit.txt
fi

# Check if we're in the right directory
if [ ! -f "streamlit_app.py" ]; then
    echo "❌ streamlit_app.py not found. Please run this script from the scripts/ directory."
    exit 1
fi

# Check if required data directories exist
if [ ! -d "../verify" ]; then
    echo "⚠️  Warning: ../verify directory not found. C++ data may not be available."
fi

if [ ! -d "../output" ]; then
    echo "⚠️  Warning: ../output directory not found. Python data may not be available."
fi

echo "🚀 Launching Streamlit app..."
echo "The app will open in your default web browser."
echo "If it doesn't open automatically, go to: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the app."
echo ""

# Launch the Streamlit app
streamlit run streamlit_app.py --server.port 8501 --server.address localhost
