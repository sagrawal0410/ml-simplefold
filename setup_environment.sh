#!/bin/bash
# Setup script for SimpleFold on slurm-login cluster
# Run this script to set up the conda environment and install dependencies

set -e  # Exit on any error

echo "Setting up SimpleFold environment on slurm-login cluster..."

# Create the target directory in scratch space
TARGET_DIR="/data/scratch-oc40/shaurya10/simplefold"
echo "Creating target directory: $TARGET_DIR"
mkdir -p "$TARGET_DIR"

# Copy the repository to scratch space
echo "Copying repository to scratch space..."
cp -r /afs/csail.mit.edu/u/s/shaurya10/ml-simplefold "$TARGET_DIR/"

# Change to the target directory
cd "$TARGET_DIR/ml-simplefold"

# Load conda module (try different methods)
echo "Loading conda module..."
if command -v module >/dev/null 2>&1; then
    module load conda
elif [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load conda
elif [ -f /usr/share/modules/init/bash ]; then
    source /usr/share/modules/init/bash
    module load conda
else
    echo "Module system not found, trying to use conda directly..."
    # Try to find conda in common locations
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
        source "/opt/conda/etc/profile.d/conda.sh"
    else
        echo "Conda not found in standard locations. Please ensure conda is installed and accessible."
        exit 1
    fi
fi

# Create conda environment
echo "Creating conda environment 'simplefold' with Python 3.10..."
conda create -n simplefold python=3.10 -y

# Activate the environment
echo "Activating conda environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate simplefold

# Upgrade pip and install build tools
echo "Upgrading pip and installing build tools..."
python -m pip install -U pip build

# Install the simplefold package in editable mode
echo "Installing simplefold package..."
pip install -e .

# Install additional dependencies that might be needed
echo "Installing additional dependencies..."
pip install jupyter notebook ipywidgets

# For MLX backend (if on Apple Silicon)
echo "Installing MLX dependencies (if supported)..."
pip install mlx==0.28.0 || echo "MLX installation failed - will use PyTorch backend"

# Install ESM for protein embeddings
echo "Installing ESM..."
pip install git+https://github.com/facebookresearch/esm.git || echo "ESM installation failed - may need manual installation"

echo "Environment setup complete!"
echo "To activate the environment, run:"
echo "  module load conda"
echo "  conda activate simplefold"
echo "  cd $TARGET_DIR/ml-simplefold"
