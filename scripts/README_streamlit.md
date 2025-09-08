# OPO Simulation Results Comparison - Streamlit App

## Overview

This Streamlit application provides an interactive interface for comparing C++ and Python OPO (Optical Parametric Oscillator) simulation results. It allows you to visualize, analyze, and compare simulation data from both implementations.

## Features

### 🔧 Data Selection

- **C++ Data**: Choose between `verify/first` (first 100 rounds) or `verify/last` (last 64 rounds)
- **Python Data**: Select rounds from the beginning or end of the simulation
- **Flexible Range Selection**: Specify exact round numbers or number of rounds

### 📊 Visualization

- **Side-by-side Heatmaps**: Compare C++ and Python data as 2D intensity maps
- **Line Plots**: View final round intensity profiles
- **Evolution Plots**: Track intensity changes over time
- **Phase Analysis**: Compare phase distributions
- **Energy Conservation**: Monitor total energy evolution

### 📈 Analysis Tools

- **Statistical Metrics**: Comprehensive statistics for both datasets
- **Comparison Metrics**: Intensity ratios and differences in orders of magnitude
- **Quality Assessment**: Automatic evaluation of agreement between results
- **Detailed Statistics**: Percentiles, standard deviations, and more

## Installation

### Prerequisites

- Python 3.8 or higher
- Required Python packages (see `requirements_streamlit.txt`)

### Setup

1. Install required packages:

   ```bash
   pip install -r requirements_streamlit.txt
   ```

2. Make the launcher script executable:
   ```bash
   chmod +x run_streamlit_app.sh
   ```

## Usage

### Quick Start

1. Navigate to the scripts directory:

   ```bash
   cd scripts/
   ```

2. Launch the app:

   ```bash
   ./run_streamlit_app.sh
   ```

   Or manually:

   ```bash
   streamlit run streamlit_app.py
   ```

3. Open your web browser to `http://localhost:8501`

### Data Requirements

#### C++ Data

- Place C++ data in `verify/first/` or `verify/last/` directories
- Files should be named `*signal*_r.dat` and `*signal*_i.dat`
- Each pair represents real and imaginary parts of the signal field

#### Python Data

- Place Python data in `output/` directory
- Files should be named `output_roundtrip_XXXXX_*.pt`
- Required files: `*_signal_real.pt` and `*_signal_imag.pt`

### Using the Interface

1. **Data Selection** (Sidebar):

   - Choose C++ dataset: "first" or "last"
   - Select Python data range: "From Start" or "From End"
   - Specify round numbers or number of rounds

2. **Load Data**:

   - Click "🔄 Load Data" button
   - Wait for data loading to complete

3. **Explore Results**:
   - View data overview and statistics
   - Examine comparison metrics
   - Use visualization tools
   - Run additional analysis

## Interface Components

### Sidebar Controls

- **C++ Data Selection**: Dropdown to choose between first/last datasets
- **Python Data Selection**: Options for round range selection
- **Round Number Inputs**: Specify exact ranges or number of rounds
- **Load Data Button**: Triggers data loading and processing

### Main Content Areas

- **Data Overview**: Summary statistics for both datasets
- **Comparison Metrics**: Key comparison indicators
- **Visualization**: Interactive plots and heatmaps
- **Additional Analysis**: Advanced analysis options

### Analysis Types

1. **Intensity Evolution**: Track maximum intensity over rounds
2. **Phase Comparison**: Compare phase distributions
3. **Energy Conservation**: Monitor total energy evolution
4. **Statistical Analysis**: Detailed statistical comparisons

## Interpretation Guide

### Comparison Metrics

- **Intensity Ratio**: Python/C++ ratio (1.0 = perfect agreement)
- **Orders of Magnitude Difference**: Logarithmic difference
- **Quality Assessment**:
  - ✅ Good Agreement: Ratio between 0.5-2.0
  - ⚠️ Moderate Difference: Ratio between 0.1-10.0
  - ❌ Significant Difference: Ratio outside 0.1-10.0

### Warning Indicators

- **Extreme Differences**: >10 orders of magnitude difference
- **Missing Data**: Files not found or corrupted
- **Range Issues**: Requested rounds not available

## Troubleshooting

### Common Issues

1. **"No data found"**: Check file paths and naming conventions
2. **"Missing files"**: Ensure all required files exist
3. **"Load failed"**: Verify data format and file integrity
4. **"App won't start"**: Check Python environment and dependencies

### Data Format Requirements

- **C++ files**: ASCII text files with numerical data
- **Python files**: PyTorch tensor files (.pt format)
- **File naming**: Must follow specified conventions
- **Data structure**: Complex field data (real + imaginary parts)

## Advanced Features

### Custom Analysis

- Modify the app code to add custom analysis functions
- Extend visualization options
- Add new comparison metrics

### Batch Processing

- Process multiple datasets
- Automated comparison reports
- Export results to files

## Technical Details

### Dependencies

- `streamlit`: Web app framework
- `matplotlib`: Plotting and visualization
- `numpy`: Numerical computations
- `torch`: PyTorch tensor operations
- `pathlib`: File path handling

### Performance Considerations

- Large datasets may take time to load
- Memory usage scales with data size
- Consider data sampling for very large datasets

## Contributing

To extend or modify the app:

1. Edit `streamlit_app.py` for main functionality
2. Update `requirements_streamlit.txt` for dependencies
3. Modify `run_streamlit_app.sh` for launch options
4. Update this README for documentation

## Support

For issues or questions:

1. Check the troubleshooting section
2. Verify data format and file locations
3. Check Python environment and dependencies
4. Review error messages in the Streamlit interface
