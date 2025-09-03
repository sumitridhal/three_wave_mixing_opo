"""
Physical constants and simulation parameters for the OPO simulation.

This module defines all the fundamental constants and simulation
parameters used throughout the codebase.
"""

import torch
from typing import Final

# Simulation grid parameters
SIZE: Final[int] = 1 << 14  # 2^14 = 16,384 points
NZ: Final[int] = 500         # Spatial discretization
NRT: Final[int] = 10000      # Number of round trips
BLKX: Final[int] = 7         # Block dimensions (for compatibility)

# Physical constants
PI: Final[float] = 3.141592653589793
C: Final[float] = 299792458 * 1e6 / 1e12  # Speed of light [μm/ps]
EPS0: Final[float] = 8.8541878128e-12 * 1e12 / 1e6  # Vacuum permittivity [W·ps/V²μm]

# Data type definitions - Updated for higher precision
DTYPE = torch.float64        # 64-bit precision for real numbers
CDTYPE = torch.complex128    # 64-bit precision for complex numbers

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# PyTorch optimization flags
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

# Memory management
TORCH_MEMORY_FRACTION = 0.9  # Use 90% of available GPU memory
