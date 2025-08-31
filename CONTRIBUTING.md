# Contributing to Three-Wave Mixing OPO Simulation

Thank you for your interest in contributing to the Three-Wave Mixing OPO Python Simulation project! This document provides guidelines and information for contributors.

## 🤝 How to Contribute

### Types of Contributions

We welcome various types of contributions:

- **🐛 Bug Reports**: Report issues and bugs
- **💡 Feature Requests**: Suggest new features and improvements
- **📚 Documentation**: Improve documentation and examples
- **🧪 Testing**: Add tests and improve test coverage
- **🔧 Code**: Implement new features or fix bugs
- **📖 Examples**: Create new examples and tutorials
- **🌐 Localization**: Translate documentation to other languages

### Before You Start

1. **Check existing issues**: Search for similar issues before creating new ones
2. **Read the documentation**: Familiarize yourself with the project structure
3. **Join discussions**: Participate in GitHub Discussions to understand the project better
4. **Set up development environment**: Follow the installation instructions

## 🚀 Getting Started

### Development Setup

1. **Fork the repository**

   ```bash
   git clone https://github.com/YOUR_USERNAME/three-wave-mixing-opo.git
   cd three-wave-mixing-opo
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   pip install -e ".[dev]"
   ```

4. **Verify installation**
   ```bash
   python -c "import src; print('Installation successful!')"
   pytest tests/ -v
   ```

### Development Workflow

1. **Create a feature branch**

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**

   - Write code following the style guidelines
   - Add tests for new functionality
   - Update documentation as needed

3. **Test your changes**

   ```bash
   # Run all tests
   pytest tests/ -v

   # Run specific tests
   pytest tests/test_crystals.py -v

   # Run with coverage
   pytest --cov=src tests/

   # Run linting
   flake8 src/ tests/
   black --check src/ tests/
   mypy src/
   ```

4. **Commit your changes**

   ```bash
   git add .
   git commit -m "feat: add new crystal type support"
   ```

5. **Push and create a pull request**
   ```bash
   git push origin feature/your-feature-name
   ```

## 📝 Code Style Guidelines

### Python Code Style

We follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) with some modifications:

- **Line length**: 88 characters (Black formatter default)
- **Import sorting**: Use `isort` for consistent import ordering
- **Type hints**: Use type hints for all function parameters and return values
- **Docstrings**: Follow Google-style docstrings

### Example Code Style

```python
"""Module for crystal property calculations."""

from typing import Dict, List, Optional, Tuple, Union
import torch
from .lib.constants import PI, C, DTYPE

class CrystalProperties:
    """Calculate crystal properties using Sellmeier equations."""

    def __init__(self, temperature: float, wavelength: float) -> None:
        """Initialize crystal properties.

        Args:
            temperature: Temperature in Celsius
            wavelength: Wavelength in micrometers

        Raises:
            ValueError: If temperature or wavelength are invalid
        """
        if temperature < -273.15:
            raise ValueError("Temperature cannot be below absolute zero")
        if wavelength <= 0:
            raise ValueError("Wavelength must be positive")

        self.temperature = temperature
        self.wavelength = wavelength
        self._properties: Optional[Dict[str, float]] = None

    def calculate_refractive_index(self) -> float:
        """Calculate refractive index using Sellmeier equations.

        Returns:
            Refractive index value

        Raises:
            RuntimeError: If calculation fails
        """
        try:
            # Implementation here
            return 2.0
        except Exception as e:
            raise RuntimeError(f"Failed to calculate refractive index: {e}")

    @property
    def properties(self) -> Dict[str, float]:
        """Get all crystal properties.

        Returns:
            Dictionary of crystal properties
        """
        if self._properties is None:
            self._properties = self._calculate_all_properties()
        return self._properties
```

### File Organization

- **File names**: Use snake_case (e.g., `crystal_properties.py`)
- **Class names**: Use PascalCase (e.g., `CrystalProperties`)
- **Function names**: Use snake_case (e.g., `calculate_refractive_index`)
- **Constants**: Use UPPER_CASE (e.g., `MAX_TEMPERATURE`)
- **Private methods**: Use leading underscore (e.g., `_calculate_all_properties`)

### Import Organization

```python
# Standard library imports
import os
import sys
from typing import Dict, List

# Third-party imports
import numpy as np
import torch

# Local imports
from .lib.constants import PI, C
from .utils import validate_input
```

## 🧪 Testing Guidelines

### Test Structure

- **Test files**: Name test files as `test_<module_name>.py`
- **Test classes**: Group related tests in classes
- **Test methods**: Use descriptive names starting with `test_`
- **Test data**: Use fixtures for common test data

### Example Test

```python
"""Tests for crystal properties module."""

import pytest
import torch
from src.crystals import MgOsPPLT


class TestMgOsPPLT:
    """Test MgO:sPPLT crystal implementation."""

    @pytest.fixture
    def crystal(self) -> MgOsPPLT:
        """Create a test crystal instance."""
        return MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )

    def test_initialization(self, crystal: MgOsPPLT) -> None:
        """Test crystal initialization."""
        assert crystal.name == "MgOsPPLT"
        assert crystal.Lcr == 1000.0
        assert crystal.T == 57.0
        assert crystal.Lambda == 7.97

    def test_refractive_index_calculation(self, crystal: MgOsPPLT) -> None:
        """Test refractive index calculation."""
        n = crystal.n(0.532, 57.0)
        assert isinstance(n, float)
        assert 1.0 < n < 10.0  # Reasonable range for optical materials

    def test_invalid_temperature(self) -> None:
        """Test handling of invalid temperature."""
        with pytest.raises(ValueError, match="Temperature cannot be negative"):
            MgOsPPLT(
                Lcr=1000.0, T=-100.0, Lambda=7.97,
                lp=0.532, ls=1.064, li=1.064
            )

    @pytest.mark.parametrize("wavelength", [0.1, 0.5, 1.0, 2.0])
    def test_wavelength_range(self, crystal: MgOsPPLT, wavelength: float) -> None:
        """Test refractive index across wavelength range."""
        n = crystal.n(wavelength, 57.0)
        assert isinstance(n, float)
        assert n > 0
```

### Test Coverage

- **Minimum coverage**: 85% (target: 90%)
- **Critical paths**: 100% coverage for core physics calculations
- **Edge cases**: Test boundary conditions and error conditions
- **Performance**: Include performance benchmarks for critical functions

## 📚 Documentation Guidelines

### Docstring Format

Use Google-style docstrings for all public functions and classes:

```python
def calculate_phase_mismatch(
    pump_wavelength: float,
    signal_wavelength: float,
    idler_wavelength: float,
    grating_period: float
) -> float:
    """Calculate phase mismatch for three-wave mixing.

    This function computes the phase mismatch factor Δk for three-wave
    mixing processes in nonlinear crystals.

    Args:
        pump_wavelength: Pump wavelength in micrometers
        signal_wavelength: Signal wavelength in micrometers
        idler_wavelength: Idler wavelength in micrometers
        grating_period: QPM grating period in micrometers

    Returns:
        Phase mismatch factor in inverse micrometers

    Raises:
        ValueError: If any wavelength is non-positive
        RuntimeError: If calculation fails due to numerical issues

    Example:
        >>> calculate_phase_mismatch(0.532, 1.064, 1.064, 7.97)
        0.001234

    Note:
        The phase mismatch is calculated using the formula:
        Δk = 2π(1/λp - 1/λs - 1/λi - 1/Λ)

        where λp, λs, λi are wavelengths and Λ is the grating period.
    """
```

### README Updates

When adding new features, update the README:

- **Feature descriptions**: Add new features to the features list
- **Usage examples**: Include examples of new functionality
- **Configuration**: Document new configuration options
- **Dependencies**: Update requirements if new dependencies are added

## 🔧 Development Tools

### Pre-commit Hooks

Install pre-commit hooks for automatic code quality checks:

```bash
pip install pre-commit
pre-commit install
```

### Code Quality Tools

- **Black**: Code formatting
- **Flake8**: Linting and style checking
- **MyPy**: Type checking
- **isort**: Import sorting
- **pytest**: Testing framework

### IDE Configuration

#### VS Code

Create `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": "./venv/bin/python",
  "python.linting.enabled": true,
  "python.linting.flake8Enabled": true,
  "python.formatting.provider": "black",
  "python.sortImports.args": ["--profile", "black"],
  "editor.formatOnSave": true,
  "editor.codeActionsOnSave": {
    "source.organizeImports": true
  }
}
```

#### PyCharm

- Enable type checking
- Configure Black as external tool
- Set up pytest configuration

## 🚨 Common Issues and Solutions

### Import Errors

```bash
# If you get import errors, ensure you're in the right directory
cd three-wave-mixing-opo
pip install -e .

# Or add the src directory to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Test Failures

```bash
# Run tests with verbose output
pytest tests/ -v -s

# Run specific test with debug output
pytest tests/test_crystals.py::TestMgOsPPLT::test_initialization -v -s

# Check test coverage
pytest --cov=src --cov-report=html tests/
```

### Performance Issues

```bash
# Profile specific functions
python -m cProfile -o profile.stats example.py
python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative').print_stats(10)"

# Use line profiler for detailed analysis
pip install line-profiler
kernprof -l -v example.py
```

## 📋 Pull Request Guidelines

### PR Checklist

Before submitting a pull request, ensure:

- [ ] **Code follows style guidelines** (run `black`, `flake8`, `mypy`)
- [ ] **Tests pass** (run `pytest tests/`)
- [ ] **Test coverage maintained** (run `pytest --cov=src tests/`)
- [ ] **Documentation updated** (docstrings, README, examples)
- [ ] **Changelog updated** (add entry to `CHANGELOG.md`)
- [ ] **No breaking changes** (or documented if necessary)

### PR Description Template

```markdown
## Description

Brief description of the changes

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Refactoring

## Testing

- [ ] Unit tests added/updated
- [ ] Manual testing performed
- [ ] Performance benchmarks included

## Documentation

- [ ] Docstrings updated
- [ ] README updated
- [ ] Examples updated

## Breaking Changes

- [ ] No breaking changes
- [ ] Breaking changes documented

## Additional Notes

Any additional information or context
```

## 🏷️ Issue Templates

### Bug Report Template

```markdown
## Bug Description

Clear description of the bug

## Steps to Reproduce

1. Step 1
2. Step 2
3. Step 3

## Expected Behavior

What should happen

## Actual Behavior

What actually happens

## Environment

- OS: [e.g., Ubuntu 20.04]
- Python: [e.g., 3.9.7]
- PyTorch: [e.g., 2.0.0]
- GPU: [e.g., RTX 3080]

## Additional Information

Screenshots, logs, or other relevant information
```

### Feature Request Template

```markdown
## Feature Description

Clear description of the requested feature

## Use Case

Why this feature is needed

## Proposed Implementation

How you think it should be implemented

## Alternatives Considered

Other approaches you've considered

## Additional Information

Any other relevant information
```

## 🤝 Community Guidelines

### Code of Conduct

- **Be respectful**: Treat all contributors with respect
- **Be inclusive**: Welcome contributors from all backgrounds
- **Be constructive**: Provide constructive feedback and suggestions
- **Be patient**: Development takes time, be patient with responses

### Communication Channels

- **GitHub Issues**: For bug reports and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Pull Requests**: For code contributions
- **Email**: For sensitive or private matters

## 📞 Getting Help

### Before Asking for Help

1. **Check documentation**: Read the README and inline documentation
2. **Search issues**: Look for similar issues in GitHub
3. **Try examples**: Run the example scripts to understand usage
4. **Check tests**: Look at test files for usage examples

### When Asking for Help

- **Be specific**: Describe your problem clearly
- **Include context**: Provide relevant code and error messages
- **Show effort**: Demonstrate what you've already tried
- **Be patient**: Allow time for maintainers to respond

## 🎯 Contribution Areas

### High Priority

- **Additional crystal types**: Implement PPLN, OPGaP, ZGP
- **Performance optimization**: Improve GPU utilization and memory efficiency
- **Testing**: Increase test coverage and add integration tests
- **Documentation**: Improve examples and tutorials

### Medium Priority

- **Visualization tools**: Add plotting and analysis capabilities
- **Benchmarking**: Create performance comparison tools
- **Validation**: Add more validation against CUDA implementation
- **Examples**: Create more complex simulation examples

### Low Priority

- **Alternative backends**: Support for other GPU frameworks
- **Cloud deployment**: Docker and cloud deployment support
- **GUI interface**: Web-based or desktop interface
- **Machine learning**: Integration with ML frameworks

## 🙏 Recognition

### Contributors

All contributors are recognized in:

- **README.md**: Contributors section
- **CHANGELOG.md**: Individual contributions
- **GitHub**: Repository contributors page
- **Releases**: Release notes and acknowledgments

### Contribution Levels

- **Contributor**: Any contribution (bug report, documentation, etc.)
- **Developer**: Code contributions and feature implementations
- **Maintainer**: Regular contributions and project maintenance
- **Core Team**: Project leadership and major decisions

---

Thank you for contributing to the Three-Wave Mixing OPO Simulation project! Your contributions help make this project better for everyone in the scientific computing community.

If you have any questions about contributing, please don't hesitate to ask in GitHub Discussions or create an issue.
