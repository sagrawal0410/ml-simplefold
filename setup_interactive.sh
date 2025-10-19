#!/bin/bash
# Simple setup for interactive notebook execution

echo "Setting up SimpleFold for interactive notebook execution..."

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
echo "  jupyter notebook sample.ipynb"
echo "  # or"
echo "  jupyter lab sample.ipynb"
