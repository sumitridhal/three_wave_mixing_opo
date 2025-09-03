"""
Python plotting utilities for OPO simulation results.

This module provides plotting functions equivalent to the MATLAB time_plot.m
script for visualizing simulation results.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from typing import Optional, Tuple, List
from pathlib import Path

# Set matplotlib to use LaTeX for better-looking plots
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': 16.5,
    'axes.grid': True,
    'grid.alpha': 0.3
})


class OPOPlotter:
    """Plotting utilities for OPO simulation results."""
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize the OPO plotter.
        
        Args:
            output_dir: Directory containing simulation output files
        """
        self.output_dir = Path(output_dir)
        
    def load_field_data(self, round_trip: int, field_type: str = "signal") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load field data for a specific round trip.
        
        Args:
            round_trip: Round trip number
            field_type: Type of field ('signal', 'pump', 'idler')
            
        Returns:
            Tuple of (real_part, imaginary_part) arrays
        """
        # Construct filenames
        real_file = self.output_dir / f"output_roundtrip_{round_trip:04d}_{field_type}_real.pt"
        imag_file = self.output_dir / f"output_roundtrip_{round_trip:04d}_{field_type}_imag.pt"
        
        if not real_file.exists() or not imag_file.exists():
            raise FileNotFoundError(f"Field data files not found for round trip {round_trip}")
        
        # Load PyTorch tensors and convert to numpy
        real_part = torch.load(real_file).cpu().numpy()
        imag_part = torch.load(imag_file).cpu().numpy()
        
        return real_part, imag_part
    
    def load_time_data(self, round_trip: int) -> np.ndarray:
        """
        Load time vector for a specific round trip.
        
        Args:
            round_trip: Round trip number
            
        Returns:
            Time array in seconds
        """
        time_file = self.output_dir / f"output_roundtrip_{round_trip:04d}_time.pt"
        
        if not time_file.exists():
            raise FileNotFoundError(f"Time data file not found for round trip {round_trip}")
        
        return torch.load(time_file).cpu().numpy()
    
    def plot_time_domain(self, 
                        round_trip: int, 
                        field_type: str = "signal",
                        cavity_length_mm: float = 20.0,
                        grid_size: int = 2**14,
                        save_plot: bool = True,
                        show_plot: bool = True) -> plt.Figure:
        """
        Plot time-domain field data equivalent to MATLAB time_plot.m.
        
        Args:
            round_trip: Round trip number to plot
            field_type: Type of field ('signal', 'pump', 'idler')
            cavity_length_mm: Cavity length in mm
            grid_size: Grid size for time resolution
            save_plot: Whether to save the plot
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib figure object
        """
        try:
            # Load field data
            real_part, imag_part = self.load_field_data(round_trip, field_type)
            
            # Create complex field
            field = real_part + 1j * imag_part
            
            # Calculate time vector (equivalent to MATLAB code)
            cavity_length_um = cavity_length_mm * 1000  # Convert mm to μm
            trt = cavity_length_um / 3e14 * 1e12  # Round trip time in ps
            dt = trt / grid_size  # Time step
            time_ps = np.arange(len(field)) * dt  # Time array in ps
            
            # Calculate intensity and phase
            intensity = np.abs(field)**2
            phase = np.angle(field)
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot intensity
            ax1.plot(time_ps, intensity, 'b-', linewidth=1.5, label=f'{field_type.capitalize()} Intensity')
            ax1.set_xlabel(r'Time (ps)', fontsize=16)
            ax1.set_ylabel(r'Normalized Signal Intensity', fontsize=16)
            ax1.set_title(f'{field_type.capitalize()} Field - Round Trip {round_trip}', fontsize=18)
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Plot phase
            ax2.plot(time_ps, phase, 'r-', linewidth=1.5, label=f'{field_type.capitalize()} Phase')
            ax2.set_xlabel(r'Time (ps)', fontsize=16)
            ax2.set_ylabel(r'Phase (radians)', fontsize=16)
            ax2.set_title(f'{field_type.capitalize()} Phase - Round Trip {round_trip}', fontsize=18)
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            
            # Save plot if requested
            if save_plot:
                plot_dir = self.output_dir / "plots"
                plot_dir.mkdir(exist_ok=True)
                plot_filename = plot_dir / f"time_plot_{field_type}_{round_trip:04d}.png"
                plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
                print(f"Plot saved: {plot_filename}")
            
            # Show plot if requested
            if show_plot:
                plt.show()
            
            return fig
            
        except Exception as e:
            print(f"Error plotting time domain data: {e}")
            raise
    
    def plot_field_comparison(self, 
                            round_trips: List[int],
                            field_type: str = "signal",
                            cavity_length_mm: float = 20.0,
                            grid_size: int = 2**14,
                            save_plot: bool = True,
                            show_plot: bool = True) -> plt.Figure:
        """
        Plot comparison of fields across multiple round trips.
        
        Args:
            round_trips: List of round trip numbers to compare
            field_type: Type of field ('signal', 'pump', 'idler')
            cavity_length_mm: Cavity length in mm
            grid_size: Grid size for time resolution
            save_plot: Whether to save the plot
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(round_trips)))
        
        for i, round_trip in enumerate(round_trips):
            try:
                # Load field data
                real_part, imag_part = self.load_field_data(round_trip, field_type)
                field = real_part + 1j * imag_part
                
                # Calculate time vector
                cavity_length_um = cavity_length_mm * 1000
                trt = cavity_length_um / 3e14 * 1e12
                dt = trt / grid_size
                time_ps = np.arange(len(field)) * dt
                
                # Calculate intensity and phase
                intensity = np.abs(field)**2
                phase = np.angle(field)
                
                # Plot with color coding
                ax1.plot(time_ps, intensity, color=colors[i], linewidth=1.5, 
                        label=f'Round {round_trip}')
                ax2.plot(time_ps, phase, color=colors[i], linewidth=1.5, 
                        label=f'Round {round_trip}')
                
            except Exception as e:
                print(f"Warning: Could not load data for round trip {round_trip}: {e}")
                continue
        
        # Configure intensity subplot
        ax1.set_xlabel(r'Time (ps)', fontsize=16)
        ax1.set_ylabel(r'Normalized Intensity', fontsize=16)
        ax1.set_title(f'{field_type.capitalize()} Field Comparison', fontsize=18)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Configure phase subplot
        ax2.set_xlabel(r'Time (ps)', fontsize=16)
        ax2.set_ylabel(r'Phase (radians)', fontsize=16)
        ax2.set_title(f'{field_type.capitalize()} Phase Comparison', fontsize=18)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        # Save plot if requested
        if save_plot:
            plot_dir = self.output_dir / "plots"
            plot_dir.mkdir(exist_ok=True)
            plot_filename = plot_dir / f"field_comparison_{field_type}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved: {plot_filename}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        
        return fig
    
    def plot_spectrum(self, 
                     round_trip: int,
                     field_type: str = "signal",
                     cavity_length_mm: float = 20.0,
                     grid_size: int = 2**14,
                     save_plot: bool = True,
                     show_plot: bool = True) -> plt.Figure:
        """
        Plot frequency domain spectrum of the field.
        
        Args:
            round_trip: Round trip number to plot
            field_type: Type of field ('signal', 'pump', 'idler')
            cavity_length_mm: Cavity length in mm
            grid_size: Grid size for time resolution
            save_plot: Whether to save the plot
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib figure object
        """
        try:
            # Load field data
            real_part, imag_part = self.load_field_data(round_trip, field_type)
            field = real_part + 1j * imag_part
            
            # Calculate time vector
            cavity_length_um = cavity_length_mm * 1000
            trt = cavity_length_um / 3e14 * 1e12
            dt = trt / grid_size
            time_ps = np.arange(len(field)) * dt
            
            # Calculate frequency domain
            field_fft = np.fft.fftshift(np.fft.fft(field))
            freq_thz = np.fft.fftshift(np.fft.fftfreq(len(field), dt * 1e-12))  # Convert to THz
            
            # Calculate power spectrum
            power_spectrum = np.abs(field_fft)**2
            
            # Create figure
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot time domain
            ax1.plot(time_ps, np.abs(field)**2, 'b-', linewidth=1.5, label='Time Domain')
            ax1.set_xlabel(r'Time (ps)', fontsize=16)
            ax1.set_ylabel(r'Intensity', fontsize=16)
            ax1.set_title(f'{field_type.capitalize()} Field - Round Trip {round_trip}', fontsize=18)
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Plot frequency domain
            ax2.plot(freq_thz, power_spectrum, 'r-', linewidth=1.5, label='Frequency Domain')
            ax2.set_xlabel(r'Frequency (THz)', fontsize=16)
            ax2.set_ylabel(r'Power Spectrum', fontsize=16)
            ax2.set_title(f'{field_type.capitalize()} Spectrum - Round Trip {round_trip}', fontsize=18)
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            
            # Save plot if requested
            if save_plot:
                plot_dir = self.output_dir / "plots"
                plot_dir.mkdir(exist_ok=True)
                plot_filename = plot_dir / f"spectrum_{field_type}_{round_trip:04d}.png"
                plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
                print(f"Spectrum plot saved: {plot_filename}")
            
            # Show plot if requested
            if show_plot:
                plt.show()
            
            return fig
            
        except Exception as e:
            print(f"Error plotting spectrum: {e}")
            raise

    def find_last_round_trip(self, field_type: str = "signal") -> int:
        """
        Find the highest round trip number for a given field type.
        
        Args:
            field_type: Type of field ('signal', 'pump', 'idler')
            
        Returns:
            The highest round trip number
            
        Raises:
            FileNotFoundError: If no files are found for the field type
        """
        import glob
        
        # Pattern to match files for the field type
        pattern = str(self.output_dir / f"output_roundtrip_*_{field_type}_real.pt")
        files = glob.glob(pattern)
        
        if not files:
            raise FileNotFoundError(f"No {field_type} data files found in {self.output_dir}")
        
        # Extract round trip numbers from filenames
        round_trips = []
        for file in files:
            filename = os.path.basename(file)
            # Extract number from filename like "output_roundtrip_0900_signal_real.pt"
            parts = filename.split('_')
            if len(parts) >= 3:
                try:
                    round_trip = int(parts[2])
                    round_trips.append(round_trip)
                except ValueError:
                    continue
        
        if not round_trips:
            raise FileNotFoundError(f"Could not parse round trip numbers from {field_type} files")
        
        # Return the highest round trip number
        return max(round_trips)

    def plot_last_round_trip(self, 
                            field_type: str = "signal",
                            cavity_length_mm: float = 20.0,
                            grid_size: int = 2**14,
                            save_plot: bool = True,
                            show_plot: bool = True) -> plt.Figure:
        """
        Automatically plot the last available round trip data.
        
        Args:
            field_type: Type of field ('signal', 'pump', 'idler')
            cavity_length_mm: Cavity length in mm
            grid_size: Grid size for time resolution
            save_plot: Whether to save the plot
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib figure object
        """
        last_round = self.find_last_round_trip(field_type)
        print(f"📊 Plotting last available round trip: {last_round}")
        return self.plot_time_domain(last_round, field_type, cavity_length_mm, grid_size, save_plot, show_plot)


def plot_time_domain_simple(round_trip: int, 
                           output_dir: str = "output",
                           field_type: str = "signal") -> None:
    """
    Simple function to plot time domain data (equivalent to MATLAB time_plot.m).
    
    Args:
        round_trip: Round trip number to plot
        output_dir: Directory containing output files
        field_type: Type of field to plot
    """
    plotter = OPOPlotter(output_dir)
    plotter.plot_time_domain(round_trip, field_type)


def plot_last_round_trip_simple(output_dir: str = "output", field_type: str = "signal") -> None:
    """
    Simple function to automatically plot the last available round trip data.
    This is equivalent to the MATLAB script that plots the last generated data.
    
    Args:
        output_dir: Directory containing output files
        field_type: Type of field to plot
    """
    plotter = OPOPlotter(output_dir)
    plotter.plot_last_round_trip(field_type)


if __name__ == "__main__":
    # Example usage
    try:
        # Create plotter for MPS output
        mps_plotter = OPOPlotter("output/mps")
        
        # Example 1: Plot the last available round trip (equivalent to MATLAB)
        print("🎯 Plotting last available round trip (MATLAB equivalent)...")
        mps_plotter.plot_last_round_trip("signal")
        
        # Example 2: Plot specific round trip
        print("\n🎯 Plotting specific round trip...")
        mps_plotter.plot_time_domain(3900, "signal")
        
        # Example 3: Plot comparison of multiple round trips
        print("\n🎯 Plotting comparison of multiple round trips...")
        mps_plotter.plot_field_comparison([3500, 3700, 3900], "signal")
        
        # Example 4: Plot spectrum
        print("\n🎯 Plotting spectrum...")
        mps_plotter.plot_spectrum(3900, "signal")
        
        # Example 5: Use simple function for last round trip
        print("\n🎯 Using simple function for last round trip...")
        plot_last_round_trip_simple("output/mps", "signal")
        
    except FileNotFoundError:
        print("No simulation data found. Run a simulation first to generate output files.")
    except Exception as e:
        print(f"Error: {e}")
