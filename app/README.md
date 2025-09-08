# OPO Simulation Results Comparison App

## 🎯 Overview

This application provides an interactive interface for comparing C++ and Python OPO (Optical Parametric Oscillator) simulation results. It includes both a Streamlit web application and CSV data files for comprehensive analysis.

## 📁 Directory Structure

```
app/
├── README.md                           # This file
├── streamlit_app.py                    # Main Streamlit application
├── requirements_streamlit.txt          # Python dependencies
├── run_streamlit_app.sh               # Launch script
├── README_streamlit.md                # Detailed Streamlit documentation
└── data/                              # CSV data files
    ├── cpp_first_comprehensive.csv    # C++ first 100 rounds (all data)
    ├── cpp_first_summary.csv          # C++ first 100 rounds (summary)
    ├── cpp_first_final_round.csv      # C++ first 100 rounds (final round)
    ├── cpp_last_comprehensive.csv     # C++ last 64 rounds (all data)
    ├── cpp_last_summary.csv           # C++ last 64 rounds (summary)
    ├── cpp_last_final_round.csv       # C++ last 64 rounds (final round)
    ├── python_first_1000_comprehensive.csv    # Python first 1000 rounds (sampled)
    ├── python_first_1000_summary.csv          # Python first 1000 rounds (summary)
    ├── python_first_1000_final_round.csv      # Python first 1000 rounds (final round)
    ├── python_mid_9000_10000_comprehensive.csv    # Python mid 9000-10000 rounds (sampled)
    ├── python_mid_9000_10000_summary.csv          # Python mid 9000-10000 rounds (summary)
    ├── python_mid_9000_10000_final_round.csv      # Python mid 9000-10000 rounds (final round)
    ├── python_last_19000_20000_comprehensive.csv  # Python last 19000-20000 rounds (sampled)
    ├── python_last_19000_20000_summary.csv        # Python last 19000-20000 rounds (summary)
    └── python_last_19000_20000_final_round.csv    # Python last 19000-20000 rounds (final round)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_streamlit.txt
```

### 2. Launch the Streamlit App

```bash
./run_streamlit_app.sh
```

Or manually:

```bash
streamlit run streamlit_app.py
```

### 3. Access the App

Open your browser to `http://localhost:8501`

## 📊 Data Files

### C++ Data

- **cpp*first*\***: First 100 rounds from `verify/first/` directory
- **cpp*last*\***: Last 64 rounds from `verify/last/` directory

### Python Data

- **python*first_1000*\***: First 1000 rounds (every 10th round sampled)
- **python*mid_9000_10000*\***: Mid 9000-10000 rounds (every 10th round sampled)
- **python*last_19000_20000*\***: Last 19000-20000 rounds (every 10th round sampled)

### CSV File Types

Each dataset includes three CSV files:

1. **comprehensive.csv**: Complete data with all rounds and time points
2. **summary.csv**: Statistical summary for each round
3. **final_round.csv**: Detailed data for the final round only

## 🔧 Features

### Streamlit Web App

- **Interactive Data Selection**: Choose between C++ first/last and Python data ranges
- **Side-by-side Visualization**: Compare C++ and Python results
- **Multiple Analysis Types**: Intensity evolution, phase comparison, energy conservation
- **Statistical Analysis**: Comprehensive metrics and comparisons
- **Real-time Loading**: Dynamic data loading with progress indicators

### CSV Data Files

- **High Precision**: All data preserved with full numerical precision
- **Multiple Formats**: Comprehensive, summary, and final round data
- **Easy Integration**: Standard CSV format for external analysis tools
- **Sampled Data**: Python data sampled every 10th round for manageability

## 📈 Data Analysis

### Available Comparisons

1. **C++ First vs Python First 1000**: Compare initial behavior
2. **C++ Last vs Python Last 19000-20000**: Compare final states
3. **Python Evolution**: Track changes from first 1000 to mid to last rounds

### Analysis Metrics

- **Intensity Evolution**: Maximum intensity over round numbers
- **Phase Comparison**: Phase distributions and coherence
- **Energy Conservation**: Total energy evolution
- **Statistical Analysis**: Mean, std, percentiles, and more

## 🎨 Visualization Options

### Heatmaps

- 2D intensity maps showing round vs time point
- Color-coded intensity levels
- Side-by-side C++ vs Python comparison

### Line Plots

- Final round intensity profiles
- Evolution plots over round numbers
- Phase and magnitude distributions

### Statistical Plots

- Box plots for intensity distributions
- Scatter plots for correlation analysis
- Histograms for data distribution

## 📋 Usage Examples

### 1. Basic Comparison

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load C++ first data
cpp_data = pd.read_csv('data/cpp_first_comprehensive.csv')

# Load Python first 1000 data
python_data = pd.read_csv('data/python_first_1000_comprehensive.csv')

# Compare final rounds
cpp_final = cpp_data[cpp_data['round'] == cpp_data['round'].max()]
python_final = python_data[python_data['round'] == python_data['round'].max()]

# Plot comparison
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(cpp_final['intensity'])
plt.title('C++ Final Round')

plt.subplot(1, 2, 2)
plt.plot(python_final['intensity'])
plt.title('Python Final Round')
plt.show()
```

### 2. Statistical Analysis

```python
# Load summary data
cpp_summary = pd.read_csv('data/cpp_first_summary.csv')
python_summary = pd.read_csv('data/python_first_1000_summary.csv')

# Compare max intensities
plt.figure(figsize=(10, 6))
plt.plot(cpp_summary['round'], cpp_summary['max_intensity'], 'r-', label='C++')
plt.plot(python_summary['round'], python_summary['max_intensity'], 'b-', label='Python')
plt.xlabel('Round Number')
plt.ylabel('Max Intensity')
plt.yscale('log')
plt.legend()
plt.title('Maximum Intensity Evolution')
plt.show()
```

## 🔍 Data Format

### Comprehensive CSV Columns

- `round`: Round number
- `time_point`: Time point index
- `real_part`: Real part of complex field
- `imag_part`: Imaginary part of complex field
- `intensity`: Field intensity (|field|²)
- `phase`: Field phase (angle)
- `magnitude`: Field magnitude (|field|)

### Summary CSV Columns

- `round`: Round number
- `max_intensity`: Maximum intensity in the round
- `mean_intensity`: Mean intensity in the round
- `std_intensity`: Standard deviation of intensity
- `min_intensity`: Minimum intensity in the round
- `total_energy`: Total energy (sum of intensities)
- `max_magnitude`: Maximum field magnitude
- `mean_magnitude`: Mean field magnitude

## ⚠️ Important Notes

### Data Sampling

- Python data is sampled every 10th round to manage file sizes
- C++ data includes all available rounds
- Sampling preserves the overall trends and behavior

### File Sizes

- Comprehensive CSV files: ~180-200 MB each
- Summary CSV files: ~1 KB each
- Final round CSV files: ~1.8 MB each

### Performance

- Large CSV files may take time to load in external tools
- Consider using data sampling for very large datasets
- Streamlit app handles data loading efficiently

## 🛠️ Troubleshooting

### Common Issues

1. **"No data found"**: Check file paths and naming conventions
2. **"Missing files"**: Ensure all required files exist
3. **"Load failed"**: Verify data format and file integrity
4. **"App won't start"**: Check Python environment and dependencies

### Data Requirements

- **C++ files**: ASCII text files with numerical data
- **Python files**: PyTorch tensor files (.pt format)
- **File naming**: Must follow specified conventions
- **Data structure**: Complex field data (real + imaginary parts)

## 📚 Additional Resources

- **Streamlit Documentation**: [streamlit.io](https://streamlit.io)
- **Pandas Documentation**: [pandas.pydata.org](https://pandas.pydata.org)
- **Matplotlib Documentation**: [matplotlib.org](https://matplotlib.org)
- **Project Repository**: See parent directory for source code

## 🤝 Contributing

To extend or modify the app:

1. Edit `streamlit_app.py` for main functionality
2. Update `requirements_streamlit.txt` for dependencies
3. Modify `run_streamlit_app.sh` for launch options
4. Update this README for documentation

## 📄 License

This project is part of the three-wave-mixing simulation suite. See the main project directory for license information.

## 🎉 Summary

This app provides a comprehensive solution for comparing C++ and Python OPO simulation results with:

- **Interactive web interface** for real-time analysis
- **High-quality CSV data** for external analysis
- **Multiple visualization options** for different analysis needs
- **Statistical tools** for quantitative comparison
- **Easy-to-use interface** for researchers and students

The combination of Streamlit web app and CSV data files makes this a versatile tool for OPO simulation analysis and comparison.
