#!/usr/bin/env python3
"""
Setup script for the Three-Wave Mixing OPO Python Simulation package.

This package provides a Python implementation of the Three-Wave Mixing
Optical Parametric Oscillator simulation using PyTorch and GPU acceleration.
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="three-wave-mixing-opo",
    version="1.0.0",
    author="Alfredo Daniel Sanchez (CUDA) -> Python Conversion",
    author_email="alfredo.daniel.sanchez@gmail.com",
    description="Python implementation of Three-Wave Mixing OPO simulation",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/three-wave-mixing-v2",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Framework :: PyTorch",
        "Topic :: Scientific/Engineering :: Physics :: Optics",
        "Topic :: Scientific/Engineering :: Physics :: Quantum Mechanics",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "pytest-cov>=2.10.0",
            "pytest-mock>=3.6.0",
            "black>=21.0.0",
            "flake8>=3.8.0",
            "mypy>=0.800",
        ],
        "viz": [
            "plotly>=5.0.0",
            "kaleido>=0.2.1",
        ],
        "profiling": [
            "memory-profiler>=0.60.0",
            "line-profiler>=3.3.0",
        ],
        "jupyter": [
            "jupyter>=1.0.0",
            "ipykernel>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "opo-sim=src.simulator:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "nonlinear-optics",
        "three-wave-mixing",
        "optical-parametric-oscillator",
        "opo",
        "photonics",
        "laser-physics",
        "quantum-optics",
        "pytorch",
        "cuda",
        "gpu-computing",
        "numerical-simulation",
        "split-step-fourier",
        "runge-kutta",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/three-wave-mixing-v2/issues",
        "Source": "https://github.com/yourusername/three-wave-mixing-v2",
        "Documentation": "https://github.com/yourusername/three-wave-mixing-v2#readme",
    },
    test_suite='tests',
    tests_require=[
        'pytest>=6.0.0',
        'pytest-cov>=2.10.0',
    ],
)
