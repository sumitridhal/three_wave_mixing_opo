#!/usr/bin/env python3
"""
Streamlit app for comparing C++ and Python OPO simulation results.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import os
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.simulator import OPOSimulator
from src.lib.logger import get_logger

# Page configuration
st.set_page_config(
    page_title="OPO Simulation Results Comparison",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
        color: #2e8b57;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def load_cpp_data(data_dir, data_type="first"):
    """Load C++ data from verify directory."""
    if data_type == "first":
        data_dir = Path("verify/first")
    else:
        data_dir = Path("verify/last")
    
    if not data_dir.exists():
        st.error(f"C++ {data_type} data directory {data_dir} not found!")
        return None
    
    # Load signal data
    signal_r_files = sorted(data_dir.glob("*signal*_r.dat"))
    signal_i_files = sorted(data_dir.glob("*signal*_i.dat"))
    
    if not signal_r_files or not signal_i_files:
        st.error(f"No signal data files found in {data_dir}")
        return None
    
    st.info(f"Found {len(signal_r_files)} C++ {data_type} signal files")
    
    # Load all available rounds
    cpp_signal_data = []
    for i in range(len(signal_r_files)):
        try:
            real_data = np.loadtxt(signal_r_files[i])
            imag_data = np.loadtxt(signal_i_files[i])
            complex_data = real_data + 1j * imag_data
            cpp_signal_data.append(complex_data)
        except Exception as e:
            st.warning(f"Could not load {data_type} file {i}: {e}")
            continue
    
    return np.array(cpp_signal_data)

def load_python_data(start_round, end_round):
    """Load Python data for specified round range."""
    output_dir = Path("output")
    
    if not output_dir.exists():
        st.error("Python output directory not found!")
        return None
    
    # Find available round files
    round_files = list(output_dir.glob("output_roundtrip_*_signal_real.pt"))
    if not round_files:
        st.error("No Python output files found!")
        return None
    
    # Extract round numbers
    available_rounds = []
    for file in round_files:
        try:
            number_str = file.stem.split('_')[-2]  # Extract round number
            available_rounds.append(int(number_str))
        except:
            continue
    
    available_rounds = sorted(available_rounds)
    st.info(f"Available Python rounds: {min(available_rounds)} to {max(available_rounds)}")
    
    # Filter rounds in requested range
    requested_rounds = [r for r in available_rounds if start_round <= r <= end_round]
    
    if not requested_rounds:
        st.error(f"No Python data found for rounds {start_round}-{end_round}")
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
                st.warning(f"Missing files for round {round_num}")
        except Exception as e:
            st.warning(f"Could not load Python round {round_num}: {e}")
    
    return np.array(python_data), requested_rounds

def create_comparison_plot(cpp_data, python_data, cpp_type, python_rounds):
    """Create comparison plot."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # C++ data heatmap
    cpp_intensity = np.abs(cpp_data)**2
    im1 = ax1.imshow(cpp_intensity, aspect='auto', origin='lower', 
                     extent=[0, cpp_data.shape[1], 0, cpp_data.shape[0]],
                     cmap='viridis')
    ax1.set_title(f'C++ Signal Intensity (verify/{cpp_type})\n{cpp_data.shape[0]} Rounds', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Round Trip')
    
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Intensity', rotation=270, labelpad=20)
    
    # Python data heatmap
    python_intensity = np.abs(python_data)**2
    im2 = ax2.imshow(python_intensity, aspect='auto', origin='lower', 
                     extent=[0, python_data.shape[1], 0, python_data.shape[0]],
                     cmap='viridis')
    ax2.set_title(f'Python Signal Intensity\nRounds {min(python_rounds)}-{max(python_rounds)}', 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Round Trip')
    
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Intensity', rotation=270, labelpad=20)
    
    # C++ final round
    cpp_final = cpp_data[-1]
    cpp_final_intensity = np.abs(cpp_final)**2
    ax3.plot(cpp_final_intensity, 'r-', linewidth=1, label=f'C++ Final Round ({cpp_data.shape[0]})')
    ax3.set_title('C++ Final Round', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Intensity')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Python final round
    python_final = python_data[-1]
    python_final_intensity = np.abs(python_final)**2
    ax4.plot(python_final_intensity, 'b-', linewidth=1, label=f'Python Final Round ({max(python_rounds)})')
    ax4.set_title('Python Final Round', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Points')
    ax4.set_ylabel('Intensity')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add comparison metrics
    cpp_max = np.max(cpp_intensity)
    python_max = np.max(python_intensity)
    ratio = python_max / cpp_max if cpp_max > 0 else 0
    
    fig.suptitle(f'C++ vs Python Comparison\n'
                 f'C++ max: {cpp_max:.2e}, Python max: {python_max:.2e}, Ratio: {ratio:.3f}',
                 fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    return fig, ratio

def calculate_statistics(data, name):
    """Calculate and display statistics."""
    intensity = np.abs(data)**2
    
    stats = {
        'Max Intensity': np.max(intensity),
        'Mean Intensity': np.mean(intensity),
        'Std Intensity': np.std(intensity),
        'Min Intensity': np.min(intensity),
        'Total Energy': np.sum(intensity),
        'Shape': data.shape
    }
    
    return stats

def main():
    # Main header
    st.markdown('<div class="main-header">🔬 OPO Simulation Results Comparison</div>', 
                unsafe_allow_html=True)
    
    # Sidebar for data selection
    st.sidebar.markdown("## 📊 Data Selection")
    
    # C++ data selection
    st.sidebar.markdown("### C++ Data")
    cpp_data_type = st.sidebar.selectbox(
        "Select C++ dataset:",
        ["first", "last"],
        help="Choose between verify/first (first 100 rounds) or verify/last (last 64 rounds)"
    )
    
    # Python data selection
    st.sidebar.markdown("### Python Data")
    python_selection_type = st.sidebar.selectbox(
        "Select Python data range:",
        ["From Start", "From End"],
        help="Choose to select rounds from the beginning or end of the simulation"
    )
    
    if python_selection_type == "From Start":
        start_round = st.sidebar.number_input(
            "Start Round:",
            min_value=0,
            value=0,
            help="Starting round number"
        )
        end_round = st.sidebar.number_input(
            "End Round:",
            min_value=start_round + 1,
            value=min(start_round + 99, 19999),
            help="Ending round number"
        )
    else:
        # From end - calculate start based on number of rounds
        num_rounds = st.sidebar.number_input(
            "Number of Rounds:",
            min_value=1,
            value=100,
            help="Number of rounds to select from the end"
        )
        end_round = st.sidebar.number_input(
            "Last Round:",
            min_value=num_rounds,
            value=19999,
            help="Last round number (will calculate start automatically)"
        )
        start_round = max(0, end_round - num_rounds + 1)
        st.sidebar.info(f"Will select rounds {start_round} to {end_round}")
    
    # Load data button
    if st.sidebar.button("🔄 Load Data", type="primary"):
        with st.spinner("Loading data..."):
            # Load C++ data
            cpp_data = load_cpp_data("verify", cpp_data_type)
            
            # Load Python data
            python_result = load_python_data(start_round, end_round)
            
            if cpp_data is not None and python_result is not None:
                python_data, python_rounds = python_result
                
                # Store in session state
                st.session_state.cpp_data = cpp_data
                st.session_state.python_data = python_data
                st.session_state.python_rounds = python_rounds
                st.session_state.cpp_type = cpp_data_type
                
                st.success("✅ Data loaded successfully!")
            else:
                st.error("❌ Failed to load data. Please check the file paths and round numbers.")
    
    # Main content area
    if 'cpp_data' in st.session_state:
        cpp_data = st.session_state.cpp_data
        python_data = st.session_state.python_data
        python_rounds = st.session_state.python_rounds
        cpp_type = st.session_state.cpp_type
        
        # Data overview
        st.markdown('<div class="section-header">📈 Data Overview</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### C++ Data")
            cpp_stats = calculate_statistics(cpp_data, "C++")
            for key, value in cpp_stats.items():
                if key == 'Shape':
                    st.metric(key, f"{value[0]} rounds × {value[1]} points")
                elif 'Intensity' in key or 'Energy' in key:
                    st.metric(key, f"{value:.2e}")
                else:
                    st.metric(key, f"{value:.6f}")
        
        with col2:
            st.markdown("### Python Data")
            python_stats = calculate_statistics(python_data, "Python")
            for key, value in python_stats.items():
                if key == 'Shape':
                    st.metric(key, f"{value[0]} rounds × {value[1]} points")
                elif 'Intensity' in key or 'Energy' in key:
                    st.metric(key, f"{value:.2e}")
                else:
                    st.metric(key, f"{value:.6f}")
        
        # Comparison metrics
        st.markdown('<div class="section-header">⚖️ Comparison Metrics</div>', unsafe_allow_html=True)
        
        cpp_max = cpp_stats['Max Intensity']
        python_max = python_stats['Max Intensity']
        ratio = python_max / cpp_max if cpp_max > 0 else 0
        difference_orders = abs(np.log10(ratio)) if ratio > 0 else float('inf')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Intensity Ratio (Python/C++)", f"{ratio:.3f}")
        
        with col2:
            st.metric("Difference (Orders of Magnitude)", f"{difference_orders:.1f}")
        
        with col3:
            if ratio > 0.5 and ratio < 2.0:
                st.success("✅ Good Agreement")
            elif ratio > 0.1 and ratio < 10.0:
                st.warning("⚠️ Moderate Difference")
            else:
                st.error("❌ Significant Difference")
        
        # Warning for extreme differences
        if difference_orders > 10:
            st.markdown("""
            <div class="warning-box">
                <strong>⚠️ Warning:</strong> The difference between C++ and Python results is extremely large 
                ({:.1f} orders of magnitude). This suggests fundamental implementation differences that need investigation.
            </div>
            """.format(difference_orders), unsafe_allow_html=True)
        
        # Visualization
        st.markdown('<div class="section-header">📊 Visualization</div>', unsafe_allow_html=True)
        
        # Create comparison plot
        fig, ratio = create_comparison_plot(cpp_data, python_data, cpp_type, python_rounds)
        st.pyplot(fig)
        
        # Additional analysis options
        st.markdown('<div class="section-header">🔍 Additional Analysis</div>', unsafe_allow_html=True)
        
        analysis_type = st.selectbox(
            "Select analysis type:",
            ["Intensity Evolution", "Phase Comparison", "Energy Conservation", "Statistical Analysis"]
        )
        
        if analysis_type == "Intensity Evolution":
            # Plot max intensity vs round number
            fig, ax = plt.subplots(figsize=(12, 6))
            
            cpp_max_evolution = [np.max(np.abs(cpp_data[i])**2) for i in range(cpp_data.shape[0])]
            python_max_evolution = [np.max(np.abs(python_data[i])**2) for i in range(python_data.shape[0])]
            
            ax.plot(range(len(cpp_max_evolution)), cpp_max_evolution, 'r-', label='C++', linewidth=2)
            ax.plot(python_rounds, python_max_evolution, 'b-', label='Python', linewidth=2)
            
            ax.set_xlabel('Round Number')
            ax.set_ylabel('Max Intensity')
            ax.set_yscale('log')
            ax.set_title('Maximum Intensity Evolution')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        elif analysis_type == "Phase Comparison":
            # Plot phase of final rounds
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            cpp_phase = np.angle(cpp_data[-1])
            python_phase = np.angle(python_data[-1])
            
            ax1.plot(cpp_phase, 'r-', linewidth=1)
            ax1.set_title('C++ Final Round Phase')
            ax1.set_xlabel('Time Points')
            ax1.set_ylabel('Phase (radians)')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(python_phase, 'b-', linewidth=1)
            ax2.set_title('Python Final Round Phase')
            ax2.set_xlabel('Time Points')
            ax2.set_ylabel('Phase (radians)')
            ax2.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        elif analysis_type == "Energy Conservation":
            # Plot total energy vs round number
            fig, ax = plt.subplots(figsize=(12, 6))
            
            cpp_energy = [np.sum(np.abs(cpp_data[i])**2) for i in range(cpp_data.shape[0])]
            python_energy = [np.sum(np.abs(python_data[i])**2) for i in range(python_data.shape[0])]
            
            ax.plot(range(len(cpp_energy)), cpp_energy, 'r-', label='C++', linewidth=2)
            ax.plot(python_rounds, python_energy, 'b-', label='Python', linewidth=2)
            
            ax.set_xlabel('Round Number')
            ax.set_ylabel('Total Energy')
            ax.set_yscale('log')
            ax.set_title('Total Energy Evolution')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        elif analysis_type == "Statistical Analysis":
            # Detailed statistical comparison
            st.markdown("### Detailed Statistical Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### C++ Statistics")
                cpp_intensity = np.abs(cpp_data)**2
                st.write(f"**Mean:** {np.mean(cpp_intensity):.2e}")
                st.write(f"**Median:** {np.median(cpp_intensity):.2e}")
                st.write(f"**Std Dev:** {np.std(cpp_intensity):.2e}")
                st.write(f"**95th Percentile:** {np.percentile(cpp_intensity, 95):.2e}")
                st.write(f"**99th Percentile:** {np.percentile(cpp_intensity, 99):.2e}")
            
            with col2:
                st.markdown("#### Python Statistics")
                python_intensity = np.abs(python_data)**2
                st.write(f"**Mean:** {np.mean(python_intensity):.2e}")
                st.write(f"**Median:** {np.median(python_intensity):.2e}")
                st.write(f"**Std Dev:** {np.std(python_intensity):.2e}")
                st.write(f"**95th Percentile:** {np.percentile(python_intensity, 95):.2e}")
                st.write(f"**99th Percentile:** {np.percentile(python_intensity, 99):.2e}")
    
    else:
        # Welcome message
        st.markdown("""
        ## Welcome to the OPO Simulation Results Comparison Tool! 🔬
        
        This interactive tool allows you to compare C++ and Python OPO simulation results.
        
        ### Features:
        - **C++ Data Selection**: Choose between `verify/first` (first 100 rounds) or `verify/last` (last 64 rounds)
        - **Python Data Selection**: Select a range of rounds from the beginning or end of the simulation
        - **Interactive Visualization**: Side-by-side comparison plots and detailed analysis
        - **Statistical Analysis**: Comprehensive metrics and statistical comparisons
        
        ### How to Use:
        1. Use the sidebar to select your C++ dataset (first or last)
        2. Choose Python data range (from start or from end)
        3. Specify the round numbers or number of rounds
        4. Click "Load Data" to load and compare the results
        5. Explore the visualizations and analysis options
        
        ### Data Requirements:
        - C++ data should be in `verify/first/` or `verify/last/` directories
        - Python data should be in `output/` directory with files named `output_roundtrip_XXXXX_*.pt`
        
        Start by configuring your data selection in the sidebar! 🚀
        """)

if __name__ == "__main__":
    main()
