"""
Pytest configuration for the OPO simulation tests.

This file contains pytest fixtures and configuration settings.
"""

import pytest
import torch
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.crystals import MgOsPPLT
from src.lib.constants import DEVICE


@pytest.fixture
def sample_crystal():
    """Provide a sample MgOsPPLT crystal for testing."""
    return MgOsPPLT(
        Lcr=1000.0, T=57.0, Lambda=7.97,
        lp=0.532, ls=1.064, li=1.064
    )


@pytest.fixture
def device_info():
    """Provide device information for testing."""
    return {
        'device': DEVICE,
        'cuda_available': torch.cuda.is_available(),
        'device_type': DEVICE.type
    }


@pytest.fixture
def test_tensor():
    """Provide a test tensor for operations testing."""
    return torch.linspace(0, 10, 100, dtype=torch.float32, device=DEVICE)


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU (deselect with '-m \"not gpu\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )


def pytest_collection_modifyitems(config, items):
    """Automatically mark tests based on their names."""
    for item in items:
        # Mark GPU tests
        if "gpu" in item.name.lower() or "cuda" in item.name.lower():
            item.add_marker(pytest.mark.gpu)
        
        # Mark slow tests
        if "slow" in item.name.lower() or "benchmark" in item.name.lower():
            item.add_marker(pytest.mark.slow)
        
        # Mark integration tests
        if "integration" in item.name.lower() or "simulation" in item.name.lower():
            item.add_marker(pytest.mark.integration)
