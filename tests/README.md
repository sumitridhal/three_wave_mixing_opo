# OPO Simulation Tests

This directory contains the test suite for the Three-Wave Mixing OPO Simulation project.

## Test Structure

```
tests/
├── __init__.py          # Test package initialization
├── conftest.py          # Pytest configuration and fixtures
├── test_core.py         # Core functionality tests
├── run_tests.py         # Simple test runner script
└── README.md            # This file
```

## Running Tests

### Option 1: Using pytest (Recommended)

```bash
# Install test dependencies
pip install -e .[dev]

# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_core.py

# Run tests with markers
pytest tests/ -m "not slow"  # Skip slow tests
pytest tests/ -m "gpu"       # Only GPU tests
```

### Option 2: Using the simple test runner

```bash
# Run basic tests without pytest
python tests/run_tests.py
```

### Option 3: Direct module execution

```bash
# Run specific test module
python tests/test_core.py
```

## Test Categories

### Core Tests (`test_core.py`)
- **Crystal Physics**: MgOsPPLT crystal properties and calculations
- **Constants**: Physical constants and simulation parameters
- **Basic Operations**: Tensor operations and complex number handling

### Test Markers

- `@pytest.mark.slow`: Tests that take longer to run
- `@pytest.mark.gpu`: Tests that require GPU/CUDA
- `@pytest.mark.integration`: Integration tests

## Adding New Tests

1. **Create test file**: `tests/test_<module_name>.py`
2. **Follow naming convention**: Test classes should start with `Test`
3. **Use fixtures**: Leverage fixtures from `conftest.py`
4. **Add markers**: Use appropriate pytest markers
5. **Update run_tests.py**: Add new modules to the test list

### Example Test Structure

```python
import pytest
from src.your_module import YourClass

class TestYourClass:
    def test_something(self, sample_crystal):
        """Test description."""
        # Test implementation
        assert True
```

## Test Dependencies

- **pytest**: Main testing framework
- **pytest-cov**: Coverage reporting
- **pytest-mock**: Mocking utilities
- **torch**: PyTorch for tensor operations

## Continuous Integration

Tests are designed to run in CI/CD environments:
- Fast execution for quick feedback
- Clear error messages for debugging
- Coverage reporting for code quality
- GPU and CPU compatibility

## Troubleshooting

### Import Errors
- Ensure you're in the project root directory
- Check that `src/` is in your Python path
- Verify package installation: `pip install -e .`

### GPU Tests Failing
- GPU tests are automatically skipped if CUDA is not available
- Use `-m "not gpu"` to skip GPU tests on CPU-only systems

### Memory Issues
- Tests use minimal memory by default
- Large tensor operations are marked as slow tests
- Use `--maxfail=1` to stop on first failure
