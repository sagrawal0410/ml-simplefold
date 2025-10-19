#!/bin/bash
# Simplified setup script for SimpleFold (no module system required)
# Run this script to set up the conda environment and install dependencies

set -e  # Exit on any error

echo "Setting up SimpleFold environment (simplified version)..."

# Create the target directory in scratch space
TARGET_DIR="/data/scratch-oc40/shaurya10/simplefold"
echo "Creating target directory: $TARGET_DIR"
mkdir -p "$TARGET_DIR"

# Copy the repository to scratch space
echo "Copying repository to scratch space..."
cp -r /afs/csail.mit.edu/u/s/shaurya10/ml-simplefold "$TARGET_DIR/"

# Change to the target directory
cd "$TARGET_DIR/ml-simplefold"

# Try to find and source conda
echo "Looking for conda installation..."
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    echo "Found conda at $HOME/miniconda3"
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    echo "Found conda at $HOME/anaconda3"
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    echo "Found conda at /opt/conda"
    source "/opt/conda/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    echo "Conda found in PATH"
else
    echo "Conda not found. Please install conda first or run:"
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  bash Miniconda3-latest-Linux-x86_64.sh"
    echo "  source ~/.bashrc"
    exit 1
fi

# Create conda environment
echo "Creating conda environment 'simplefold' with Python 3.10..."
conda create -n simplefold python=3.10 -y

# Activate the environment
echo "Activating conda environment..."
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
echo "  source ~/miniconda3/etc/profile.d/conda.sh  # or wherever conda is installed"
echo "  conda activate simplefold"
echo "  cd $TARGET_DIR/ml-simplefold"
