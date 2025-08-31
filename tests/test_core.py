#!/usr/bin/env python3
"""
Core functionality tests for the OPO simulation.

Tests the basic functionality of crystals, fields, and core operations.
"""

import pytest
import torch
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.crystals import MgOsPPLT
from src.lib.constants import PI, C, EPS0, DTYPE, DEVICE


class TestCrystalPhysics:
    """Test crystal physics calculations."""
    
    def test_mgospplt_initialization(self):
        """Test MgOsPPLT crystal initialization."""
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        
        assert crystal.Lcr == 1000.0
        assert crystal.T == 57.0
        assert crystal.Lambda == 7.97
        assert crystal.lp == 0.532
        assert crystal.ls == 1.064
        assert crystal.li == 1.064
    
    def test_refractive_index_calculation(self):
        """Test refractive index calculation using Sellmeier equations."""
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        
        # Test pump wavelength (532 nm)
        n_pump = crystal.n(0.532, 57.0)
        assert isinstance(n_pump, float)
        assert 1.0 < n_pump < 10.0  # Reasonable range for optical materials
        
        # Test signal wavelength (1064 nm)
        n_signal = crystal.n(1.064, 57.0)
        assert isinstance(n_signal, float)
        assert 1.0 < n_signal < 10.0
        
        # Test temperature dependence
        n_pump_60 = crystal.n(0.532, 60.0)
        assert abs(n_pump - n_pump_60) < 0.1  # Small temperature effect
    
    def test_group_velocity_calculation(self):
        """Test group velocity calculation."""
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        
        vp = crystal.vp
        vs = crystal.vs
        vi = crystal.vi
        
        assert isinstance(vp, float)
        assert isinstance(vs, float)
        assert isinstance(vi, float)
        
        # Group velocities should be positive and reasonable
        assert vp > 0
        assert vs > 0
        assert vi > 0
        assert vp < 1000  # μm/ps
        assert vs < 1000
        assert vi < 1000
    
    def test_dispersion_coefficients(self):
        """Test dispersion coefficient calculations."""
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        
        # Test GVD coefficients
        b2p = crystal.b2p
        b2s = crystal.b2s
        b2i = crystal.b2i
        
        assert isinstance(b2p, float)
        assert isinstance(b2s, float)
        assert isinstance(b2i, float)
        
        # GVD should be small positive values
        assert b2p > 0
        assert b2s > 0
        assert b2i > 0
    
    def test_absorption_coefficients(self):
        """Test absorption coefficient calculations."""
        crystal = MgOsPPLT(
            Lcr=1000.0, T=57.0, Lambda=7.97,
            lp=0.532, ls=1.064, li=1.064
        )
        
        alpha_p = crystal.alpha_crp
        alpha_s = crystal.alpha_crs
        alpha_i = crystal.alpha_cri
        
        assert isinstance(alpha_p, float)
        assert isinstance(alpha_s, float)
        assert isinstance(alpha_i, float)
        
        # Absorption should be small positive values
        assert alpha_p >= 0
        assert alpha_s >= 0
        assert alpha_i >= 0


class TestConstants:
    """Test physical constants and simulation parameters."""
    
    def test_physical_constants(self):
        """Test physical constants are correctly defined."""
        assert abs(PI - 3.141592653589793) < 1e-10
        assert abs(C - 299792458 * 1e6 / 1e12) < 1e-10  # μm/ps
        assert abs(EPS0 - 8.8541878128e-12 * 1e12 / 1e6) < 1e-10  # W·ps/V²μm
    
    def test_data_types(self):
        """Test PyTorch data types are correctly set."""
        assert DTYPE == torch.float32
        assert DEVICE in [torch.device('cpu'), torch.device('cuda')]


class TestBasicOperations:
    """Test basic mathematical operations."""
    
    def test_tensor_creation(self):
        """Test tensor creation and basic operations."""
        # Create test tensors
        x = torch.linspace(0, 10, 100, dtype=DTYPE, device=DEVICE)
        y = torch.sin(x)
        
        assert x.shape == (100,)
        assert y.shape == (100,)
        assert x.dtype == DTYPE
        assert y.dtype == DTYPE
        
        # Test basic operations
        z = x + y
        assert z.shape == (100,)
        assert torch.allclose(z, x + y, atol=1e-6)
    
    def test_complex_operations(self):
        """Test complex number operations."""
        # Create complex tensor
        real_part = torch.ones(10, dtype=DTYPE, device=DEVICE)
        imag_part = torch.zeros(10, dtype=DTYPE, device=DEVICE)
        complex_tensor = torch.complex(real_part, imag_part)
        
        assert complex_tensor.shape == (10,)
        assert complex_tensor.dtype == torch.complex64
        
        # Test complex conjugate
        conj = torch.conj(complex_tensor)
        assert torch.allclose(conj, complex_tensor, atol=1e-6)


def run_basic_tests():
    """Run basic functionality tests."""
    print("=" * 60)
    print("CORE FUNCTIONALITY TESTS")
    print("=" * 60)
    
    # Test constants
    print("Testing physical constants...")
    test_constants = TestConstants()
    test_constants.test_physical_constants()
    test_constants.test_data_types()
    print("✅ Constants tests passed")
    
    # Test basic operations
    print("Testing basic operations...")
    test_operations = TestBasicOperations()
    test_operations.test_tensor_creation()
    test_operations.test_complex_operations()
    print("✅ Basic operations tests passed")
    
    # Test crystal physics
    print("Testing crystal physics...")
    test_crystal = TestCrystalPhysics()
    test_crystal.test_mgospplt_initialization()
    test_crystal.test_refractive_index_calculation()
    test_crystal.test_group_velocity_calculation()
    test_crystal.test_dispersion_coefficients()
    test_crystal.test_absorption_coefficients()
    print("✅ Crystal physics tests passed")
    
    print("\n🎉 All core functionality tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_basic_tests()
