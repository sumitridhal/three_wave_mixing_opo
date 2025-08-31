"""
Three-Wave Mixing OPO Simulation - Python Implementation

A high-performance Python implementation of the Three-Wave Mixing
Optical Parametric Oscillator simulation using PyTorch and JIT compilation.

Author: Converted from CUDA implementation by Alfredo Daniel Sanchez
"""

__version__ = "1.0.0"
__author__ = "Alfredo Daniel Sanchez (CUDA) -> Python Conversion"

from .simulator import OPOSimulator
from .crystals import MgOsPPLT, PPLN, MgOPPLN, OPGaP, ZGP
from .cavity import Cavity
from .fields import EFields
from .solver import Solver

__all__ = [
    "OPOSimulator",
    "MgOsPPLT", "PPLN", "MgOPPLN", "OPGaP", "ZGP",
    "Cavity", "EFields", "Solver"
]
