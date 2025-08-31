"""
Utility functions for timing, memory management, and GPU optimization.

This module provides optimized utilities for performance monitoring
and memory management in the OPO simulation.
"""

import torch
import time
import gc
from typing import Optional, Callable, Any
from contextlib import contextmanager
from .constants import DEVICE, TORCH_MEMORY_FRACTION

class TimingUtils:
    """High-performance timing utilities with GPU synchronization."""
    
    def __init__(self):
        self.start_times = {}
        self.total_times = {}
    
    def start(self, name: str) -> None:
        """Start timing an operation."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_times[name] = time.time()
    
    def stop(self, name: str) -> float:
        """Stop timing an operation and return elapsed time."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        if name not in self.start_times:
            raise ValueError(f"Timing for '{name}' was not started")
        
        elapsed = time.time() - self.start_times[name]
        
        if name not in self.total_times:
            self.total_times[name] = 0.0
        self.total_times[name] += elapsed
        
        del self.start_times[name]
        return elapsed
    
    def get_total(self, name: str) -> float:
        """Get total accumulated time for an operation."""
        return self.total_times.get(name, 0.0)
    
    def reset(self, name: Optional[str] = None) -> None:
        """Reset timing for specific operation or all operations."""
        if name is None:
            self.total_times.clear()
        else:
            self.total_times.pop(name, None)

@contextmanager
def timing_context(description: str = "Operation"):
    """Context manager for timing operations."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start_time = time.time()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed = time.time() - start_time
        print(f"{description}: {elapsed:.4f} seconds")

class MemoryManager:
    """GPU memory management and optimization."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._setup_memory_fraction()
    
    def _setup_memory_fraction(self) -> None:
        """Setup GPU memory fraction."""
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(TORCH_MEMORY_FRACTION)
    
    def get_memory_info(self) -> dict:
        """Get current GPU memory information."""
        if not torch.cuda.is_available():
            return {
                'allocated_mb': 0.0,
                'cached_mb': 0.0,
                'utilization_percent': 0.0,
                'device': 'CPU'
            }
        
        allocated = torch.cuda.memory_allocated() / 1024**2
        cached = torch.cuda.memory_reserved() / 1024**2
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        utilization = (allocated / total) * 100 if total > 0 else 0
        
        return {
            'allocated_mb': allocated,
            'cached_mb': cached,
            'total_mb': total,
            'utilization_percent': utilization,
            'device': 'CUDA'
        }
    
    def optimize_memory(self) -> None:
        """Optimize GPU memory usage."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
    
    def clear_cache(self) -> None:
        """Clear GPU memory cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class ProgressTracker:
    """Progress tracking with GPU synchronization."""
    
    def __init__(self, total: int, description: str = "Progress"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()
        self.last_update = time.time()
        self.update_interval = 1.0  # Update every second
    
    def update(self, increment: int = 1) -> None:
        """Update progress."""
        self.current += increment
        current_time = time.time()
        
        # Update display periodically to avoid spam
        if current_time - self.last_update >= self.update_interval:
            self._display_progress()
            self.last_update = current_time
    
    def _display_progress(self) -> None:
        """Display current progress."""
        percentage = (self.current / self.total) * 100
        elapsed = time.time() - self.start_time
        
        if self.current > 0:
            eta = (elapsed / self.current) * (self.total - self.current)
            print(f"{self.description}: {percentage:.1f}% ({self.current}/{self.total}) - ETA: {eta:.1f}s")
        else:
            print(f"{self.description}: {percentage:.1f}% ({self.current}/{self.total})")

def check_nan_tensor(tensor: torch.Tensor) -> bool:
    """Check if tensor contains NaN values."""
    return bool(torch.isnan(tensor).any().item())

def check_inf_tensor(tensor: torch.Tensor) -> bool:
    """Check if tensor contains infinite values."""
    return bool(torch.isinf(tensor).any().item())

def validate_simulation_state(
    pump: torch.Tensor,
    signal: torch.Tensor,
    idler: torch.Tensor,
    step: int
) -> bool:
    """Validate simulation state for numerical stability."""
    # Check for NaN values
    if check_nan_tensor(pump) or check_nan_tensor(signal) or check_nan_tensor(idler):
        print(f"Warning: NaN values detected at step {step}")
        return False
    
    # Check for infinite values
    if check_inf_tensor(pump) or check_inf_tensor(signal) or check_inf_tensor(idler):
        print(f"Warning: Infinite values detected at step {step}")
        return False
    
    # Check for reasonable power values
    pump_power = torch.abs(pump).max().item()
    signal_power = torch.abs(signal).max().item()
    idler_power = torch.abs(idler).max().item()
    
    if pump_power > 1e6 or signal_power > 1e6 or idler_power > 1e6:
        print(f"Warning: Unusually high power values at step {step}")
        return False
    
    return True

# Global instances
timing_utils = TimingUtils()
memory_manager = MemoryManager()
progress_tracker = None

def get_progress_tracker(total: int, description: str = "Progress") -> ProgressTracker:
    """Get or create a progress tracker."""
    global progress_tracker
    if progress_tracker is None:
        progress_tracker = ProgressTracker(total, description)
    return progress_tracker

# Export all utilities
__all__ = [
    "TimingUtils", "MemoryManager", "ProgressTracker",
    "timing_context", "check_nan_tensor", "check_inf_tensor",
    "validate_simulation_state", "get_progress_tracker",
    "timing_utils", "memory_manager"
]
