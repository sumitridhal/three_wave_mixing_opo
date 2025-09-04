# Example Scripts

This directory contains example scripts demonstrating how to use the OPO simulation library.

## Scripts

### `example_plotting.py`

Demonstrates plotting capabilities of the simulation.

- Shows how to plot field intensities, phases, and power spectra
- Example of data visualization and analysis
- Good starting point for custom plotting

**Usage:**

```bash
python scripts/examples/example_plotting.py
```

### `main-cuda.py`

CUDA-based simulation example.

- Demonstrates CUDA GPU acceleration
- Full simulation with CUDA backend
- Example of high-performance computing setup

**Usage:**

```bash
python scripts/examples/main-cuda.py
```

### `main-mps.py`

MPS (Metal Performance Shaders) simulation example.

- Demonstrates Apple Silicon GPU acceleration
- Optimized for M1/M2 Macs
- Full simulation with MPS backend

**Usage:**

```bash
python scripts/examples/main-mps.py
```

### `mini-mps.py`

Simplified MPS example with command-line interface.

- Clean, minimal example
- Command-line argument support (`--rounds`, `--verbose`, etc.)
- Good for learning the API
- Includes plotting and data saving

**Usage:**

```bash
# Basic usage
python scripts/examples/mini-mps.py --rounds 10

# With verbose output
python scripts/examples/mini-mps.py --rounds 5 --verbose

# With custom parameters
python scripts/examples/mini-mps.py --rounds 20 --power 8.0 --waist 25.0
```

## Command-line Options (mini-mps.py)

- `--rounds N`: Number of round trips (default: 100)
- `--power P`: Input power in Watts (default: 6.0)
- `--waist W`: Beam waist in μm (default: 31.0)
- `--fwhm F`: FWHM in ps (default: 1.0)
- `--save-interval N`: Save every N rounds (default: 10)
- `--verbose`: Enable verbose output

## Learning Path

1. Start with `mini-mps.py` to understand the basic API
2. Look at `example_plotting.py` for visualization
3. Try `main-mps.py` or `main-cuda.py` for full simulations
4. Modify examples to create your own simulations

## Output

Examples generate:

- Console output with simulation progress
- Plot files (saved to `output/plots/`)
- Data files (saved to `output/simulations/`)
- Log files (saved to `logs/`)
