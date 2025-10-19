#!/bin/bash
# Setup with virtual environment for interactive notebook execution

echo "Setting up SimpleFold with virtual environment..."

# Create virtual environment
echo "Creating virtual environment..."
python -m venv simplefold_env

# Activate virtual environment
echo "Activating virtual environment..."
source simplefold_env/bin/activate

# Upgrade pip
echo "Upgrading pip..."
python -m pip install --upgrade pip

# Install the package in development mode
echo "Installing simplefold package..."
python -m pip install -e .

# Install jupyter and required packages
echo "Installing jupyter and dependencies..."
python -m pip install jupyter notebook ipywidgets

# Install visualization packages
echo "Installing visualization packages..."
python -m pip install py3Dmol

echo "Setup complete!"
echo "To run the notebook:"
echo "  source simplefold_env/bin/activate"
echo "  jupyter notebook sample.ipynb"
echo "  # or"
echo "  jupyter lab sample.ipynb"
