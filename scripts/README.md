# Scripts Directory

This directory contains organized scripts for the Three-Wave Mixing OPO simulation project.

## Directory Structure

### 📊 `analysis/`

Scripts for analyzing simulation results and debugging:

- `analyze_cpp_output.py` - Analyze C++ output data
- `debug_signal_evolution.py` - Debug signal field evolution
- `detailed_analysis.py` - Detailed step-by-step analysis
- `investigate_noise_scaling.py` - Investigate noise scaling issues
- `precision_analysis.py` - Compare floating-point precision

### 🔄 `comparison/`

Scripts for comparing Python vs C++ implementations:

- `compare_10_rounds.py` - Compare first 10 round trips
- `compare_python_cpp.py` - General comparison script
- `full_100_rounds_compare.py` - Full 100-round comparison
- `quick_compare.py` - Quick 5-round comparison

### 📚 `examples/`

Example scripts demonstrating usage:

- `example_plotting.py` - Plotting examples
- `main-cuda.py` - CUDA example
- `main-mps.py` - MPS example
- `mini-mps.py` - Simplified MPS example

### 🛠️ `utilities/`

Utility scripts for testing and plotting:

- `plot_*.py` - Various plotting utilities
- `test_*.py` - Testing and validation scripts

## Usage

Each subdirectory contains scripts with specific purposes. See individual README files in each subdirectory for detailed usage instructions.

## Running Scripts

Most scripts can be run from the project root:

```bash
# Analysis scripts
python scripts/analysis/precision_analysis.py

# Comparison scripts
python scripts/comparison/quick_compare.py

# Example scripts
python scripts/examples/mini-mps.py --rounds 10 --verbose
```
