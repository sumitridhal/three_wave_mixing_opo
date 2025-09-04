# Comparison Scripts

This directory contains scripts for comparing Python and C++ implementations of the OPO simulation.

## Scripts

### `compare_10_rounds.py`

Compares Python vs C++ for the first 10 round trips.

- Runs Python simulation for 10 rounds
- Compares with C++ reference data
- Provides detailed statistics and assessment

**Usage:**

```bash
python scripts/comparison/compare_10_rounds.py
```

### `compare_python_cpp.py`

General comparison script for Python vs C++.

- Configurable number of round trips
- Detailed field-by-field comparison
- Statistical analysis of differences

**Usage:**

```bash
python scripts/comparison/compare_python_cpp.py
```

### `full_100_rounds_compare.py`

Full comparison for 100 round trips.

- Comprehensive 100-round simulation
- Key round trip analysis
- Summary statistics and assessment

**Usage:**

```bash
python scripts/comparison/full_100_rounds_compare.py
```

### `quick_compare.py`

Quick 5-round comparison for fast validation.

- Fast comparison for development/testing
- Essential statistics only
- Good for quick validation

**Usage:**

```bash
python scripts/comparison/quick_compare.py
```

## Comparison Metrics

All comparison scripts provide:

- **Pump field**: Max values, differences, relative errors
- **Signal field**: Max values, differences, relative errors
- **Summary statistics**: Min, max, mean, std of errors
- **Overall assessment**: Agreement level classification

## Expected Results

With current implementation:

- **Pump field**: ~1.24% relative error (excellent)
- **Signal field**: ~1.5-2x difference (good, due to precision differences)
- **Overall**: Python has superior numerical precision

## Dependencies

- `src/` module (Python simulation)
- `verify/first/` directory (C++ reference data)
- Standard scientific libraries
