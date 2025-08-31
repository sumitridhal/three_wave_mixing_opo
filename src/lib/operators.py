"""
Optimized complex number operations using JIT compilation.

This module provides fast complex number operations that are
compiled just-in-time for optimal performance.
"""

import torch
import torch.jit
from typing import Union, Tuple
from .constants import DTYPE, CDTYPE

# JIT-compiled complex number operations
@torch.jit.script
def complex_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Add two complex tensors."""
    return a + b

@torch.jit.script
def complex_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply two complex tensors."""
    return a * b

@torch.jit.script
def complex_conjugate(a: torch.Tensor) -> torch.Tensor:
    """Get complex conjugate of tensor."""
    return torch.conj(a)

@torch.jit.script
def complex_abs_squared(a: torch.Tensor) -> torch.Tensor:
    """Calculate |a|² for complex tensor."""
    return torch.real(a * torch.conj(a))

@torch.jit.script
def complex_phase(a: torch.Tensor) -> torch.Tensor:
    """Calculate phase angle of complex tensor."""
    return torch.angle(a)

@torch.jit.script
def complex_exp(phase: torch.Tensor) -> torch.Tensor:
    """Calculate e^(i*phase) for real phase tensor."""
    return torch.exp(1j * phase)

def complex_linspace(start: float, end: float, size: int) -> torch.Tensor:
    """Create linearly spaced complex tensor."""
    real_part = torch.linspace(start, end, size, dtype=DTYPE)
    imag_part = torch.zeros_like(real_part)
    return torch.complex(real_part, imag_part)

@torch.jit.script
def fft_shift_1d(x: torch.Tensor) -> torch.Tensor:
    """Shift zero-frequency component to center of spectrum."""
    return torch.fft.fftshift(x, dim=-1)

@torch.jit.script
def ifft_shift_1d(x: torch.Tensor) -> torch.Tensor:
    """Inverse of fft_shift_1d."""
    return torch.fft.ifftshift(x, dim=-1)

@torch.jit.script
def fft_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale FFT result by factor."""
    return x * scale

# Vectorized operations for performance
@torch.jit.script
def vectorized_fft(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Vectorized FFT operation."""
    if inverse:
        return torch.fft.ifft(x, dim=-1)
    else:
        return torch.fft.fft(x, dim=-1)

@torch.jit.script
def vectorized_fft_shift(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Vectorized FFT shift operation."""
    if inverse:
        return torch.fft.ifftshift(x, dim=-1)
    else:
        return torch.fft.fftshift(x, dim=-1)

# Memory-optimized operations
@torch.jit.script
def inplace_complex_multiply(a: torch.Tensor, b: torch.Tensor) -> None:
    """In-place complex multiplication to save memory."""
    a.mul_(b)

@torch.jit.script
def inplace_complex_add(a: torch.Tensor, b: torch.Tensor) -> None:
    """In-place complex addition to save memory."""
    a.add_(b)

# Batch operations for multiple fields
@torch.jit.script
def batch_complex_operations(
    pump: torch.Tensor,
    signal: torch.Tensor, 
    idler: torch.Tensor,
    operation: str = "multiply"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform batch operations on three field tensors."""
    if operation == "multiply":
        return pump * signal, signal * idler, idler * pump
    elif operation == "add":
        return pump + signal, signal + idler, idler + pump
    elif operation == "conjugate":
        return torch.conj(pump), torch.conj(signal), torch.conj(idler)
    else:
        return pump, signal, idler

# Export all functions
__all__ = [
    "complex_add", "complex_multiply", "complex_conjugate",
    "complex_abs_squared", "complex_phase", "complex_exp",
    "complex_linspace", "fft_shift_1d", "ifft_shift_1d",
    "fft_scale", "vectorized_fft", "vectorized_fft_shift",
    "inplace_complex_multiply", "inplace_complex_add",
    "batch_complex_operations"
]
