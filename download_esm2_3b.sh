#!/bin/bash

# Script to download ESM2_3B model to scratch space
# This avoids disk quota issues by downloading to /data/scratch-oc40/shaurya10/

echo "ESM2_3B Download Script"
echo "======================="

# Set up directories
SCRATCH_DIR="/data/scratch-oc40/shaurya10"
TORCH_CACHE="$SCRATCH_DIR/torch_cache"
HF_CACHE="$SCRATCH_DIR/huggingface_cache"

# Create directories
mkdir -p "$TORCH_CACHE"
mkdir -p "$HF_CACHE"

# Set environment variables
export TORCH_HOME="$TORCH_CACHE"
export HF_HOME="$HF_CACHE"

echo "Torch cache: $TORCH_CACHE"
echo "HuggingFace cache: $HF_CACHE"

# Install transformers if not already installed
echo "Installing transformers if needed..."
pip install transformers --quiet

# Download the model
echo "Downloading ESM2_3B model (~11GB)..."
echo "This may take a while..."

python3 -c "
import os
import torch
from transformers import EsmModel, EsmTokenizer

# Set cache directories
os.environ['TORCH_HOME'] = '$TORCH_CACHE'
os.environ['HF_HOME'] = '$HF_CACHE'

print('Loading ESM2_3B model...')
model_name = 'facebook/esm2_t33_650M_UR50D'
tokenizer = EsmTokenizer.from_pretrained(model_name)
model = EsmModel.from_pretrained(model_name)

print('✓ ESM2_3B model downloaded successfully!')
print(f'Model saved to: $HF_CACHE')

# Test the model
print('Testing model...')
test_sequence = 'MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG'
inputs = tokenizer(test_sequence, return_tensors='pt', add_special_tokens=True)

with torch.no_grad():
    outputs = model(**inputs)

print(f'✓ Model test successful! Output shape: {outputs.last_hidden_state.shape}')
"

echo ""
echo "======================="
echo "Download complete!"
echo ""
echo "To use in your notebook, run these commands first:"
echo "export TORCH_HOME=$TORCH_CACHE"
echo "export HF_HOME=$HF_CACHE"
echo ""
echo "Or add this to your notebook:"
echo "import os"
echo "os.environ['TORCH_HOME'] = '$TORCH_CACHE'"
echo "os.environ['HF_HOME'] = '$HF_CACHE'"
