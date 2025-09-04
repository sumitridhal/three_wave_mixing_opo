# Utility Scripts

This directory contains utility scripts for testing, validation, and plotting.

## Scripts

### Plotting Utilities

#### `plot_all_signal_data.py`

Plots all signal data from output files.

- Loads and visualizes signal field data
- Creates comprehensive signal plots
- Useful for data analysis

#### `plot_last_generated.py`

Plots the most recently generated data.

- Automatically finds latest output files
- Quick visualization of recent results
- Convenient for monitoring simulations

#### `plot_mps_signal.py`

Specialized plotting for MPS simulation results.

- MPS-specific data loading and plotting
- Optimized for MPS output format
- Signal field visualization

#### `plot_signal_intensity.py`

Plots signal field intensity.

- Focuses on signal field intensity
- Time and frequency domain plots
- Intensity analysis

### Testing Scripts

#### `test_accurate.py`

Comprehensive testing suite for accurate validation.

- Tests individual functions and components
- Validates input/output accuracy
- Unit and integration tests
- Uses `--verbose` flag for debug output

**Usage:**

```bash
python scripts/utilities/test_accurate.py
```

#### `test_initial_signal.py`

Tests initial signal field values.

- Compares Python vs C++ initial signal fields
- Validates noise initialization
- Tests one round trip evolution

**Usage:**

```bash
python scripts/utilities/test_initial_signal.py
```

#### `test_signal_init.py`

Tests signal field initialization.

- Focuses on signal field setup
- Validates initialization process
- Debugging tool for initialization issues

**Usage:**

```bash
python scripts/utilities/test_signal_init.py
```

## Usage Patterns

### For Development

```bash
# Run tests during development
python scripts/utilities/test_accurate.py

# Quick validation
python scripts/utilities/test_initial_signal.py
```

### For Analysis

```bash
# Plot recent results
python scripts/utilities/plot_last_generated.py

# Analyze signal data
python scripts/utilities/plot_all_signal_data.py
```

### For Debugging

```bash
# Test specific components
python scripts/utilities/test_signal_init.py

# Validate initialization
python scripts/utilities/test_initial_signal.py
```

## Output

Utility scripts generate:

- Test results and validation reports
- Plot files (saved to `output/plots/`)
- Debug information and logs
- Analysis reports

## Dependencies

- `src/` module (simulation code)
- `verify/` directory (reference data)
- Standard scientific libraries
- Matplotlib for plotting
