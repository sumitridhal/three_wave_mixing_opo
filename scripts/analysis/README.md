# Analysis Scripts

This directory contains scripts for analyzing simulation results, debugging issues, and investigating numerical behavior.

## Scripts

### `analyze_cpp_output.py`

Analyzes C++ output data from the `verify/` directory.

- Loads C++ field data for specified round trips
- Calculates statistics (max, mean, std) for real, imaginary, and absolute values
- Provides detailed field analysis

**Usage:**

```bash
python scripts/analysis/analyze_cpp_output.py
```

### `debug_signal_evolution.py`

Debugs signal field evolution in detail.

- Analyzes signal field evolution over 20 round trips
- Tracks field values after SSFM, cavity effects, and repumping
- Creates evolution plots and summary statistics

**Usage:**

```bash
python scripts/analysis/debug_signal_evolution.py
```

### `detailed_analysis.py`

Performs step-by-step analysis of a single round trip.

- Breaks down field evolution within one round trip
- Shows field statistics after each major operation
- Useful for pinpointing specific issues

**Usage:**

```bash
python scripts/analysis/detailed_analysis.py
```

### `investigate_noise_scaling.py`

Investigates noise initialization and scaling differences.

- Compares Python and C++ noise generation
- Tests different noise levels
- Analyzes C++ input signal data

**Usage:**

```bash
python scripts/analysis/investigate_noise_scaling.py
```

### `precision_analysis.py`

Comprehensive floating-point precision analysis.

- Compares C++ (float32) vs Python (float64) precision
- Tests arithmetic operations and accumulation errors
- Analyzes physical constants precision
- Explains differences in simulation results

**Usage:**

```bash
python scripts/analysis/precision_analysis.py
```

## Output

Analysis scripts generate:

- Console output with detailed statistics
- Plot files (saved to `output/plots/`)
- Analysis reports

## Dependencies

All analysis scripts require:

- `src/` module (simulation code)
- `verify/` directory (C++ reference data)
- Standard Python scientific libraries (numpy, matplotlib, torch)
