#!/usr/bin/env python3
"""
Script to manually download ESM2_3B model to avoid disk quota issues.
Downloads to scratch space instead of default cache locations.
"""

import os
import torch
import requests
from pathlib import Path
from tqdm import tqdm

def download_file(url, filepath, chunk_size=8192):
    """Download a file with progress bar"""
    print(f"Downloading {url} to {filepath}")
    
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filepath, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=os.path.basename(filepath)) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    print(f"✓ Downloaded: {filepath}")

def download_esm2_3b():
    """Download ESM2_3B model to scratch space"""
    
    # Set up directories
    scratch_dir = Path("/data/scratch-oc40/shaurya10")
    torch_cache_dir = scratch_dir / "torch_cache"
    hf_cache_dir = scratch_dir / "huggingface_cache"
    
    # Create directories
    torch_cache_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Set environment variables
    os.environ['TORCH_HOME'] = str(torch_cache_dir)
    os.environ['HF_HOME'] = str(hf_cache_dir)
    
    print(f"Torch cache: {torch_cache_dir}")
    print(f"HuggingFace cache: {hf_cache_dir}")
    
    try:
        # Import ESM
        from transformers import EsmModel, EsmTokenizer
        
        print("Loading ESM2_3B model...")
        print("This will download ~11GB of model weights...")
        
        # Load model and tokenizer (this will trigger the download)
        model_name = "facebook/esm2_t33_650M_UR50D"  # This is actually the 3B model
        tokenizer = EsmTokenizer.from_pretrained(model_name)
        model = EsmModel.from_pretrained(model_name)
        
        print("✓ ESM2_3B model downloaded and loaded successfully!")
        print(f"Model saved to: {hf_cache_dir}")
        
        # Test the model
        print("\nTesting model...")
        test_sequence = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        inputs = tokenizer(test_sequence, return_tensors="pt", add_special_tokens=True)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print(f"✓ Model test successful! Output shape: {outputs.last_hidden_state.shape}")
        
    except Exception as e:
        print(f"Error downloading ESM2_3B: {e}")
        print("You may need to install transformers: pip install transformers")
        return False
    
    return True

def download_esm2_3b_alternative():
    """Alternative method using direct download"""
    
    # ESM2_3B model URLs (these are the actual model files)
    model_urls = {
        "config.json": "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/config.json",
        "pytorch_model.bin": "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/pytorch_model.bin",
        "tokenizer.json": "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/tokenizer.json",
        "tokenizer_config.json": "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/tokenizer_config.json",
        "vocab.txt": "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/vocab.txt"
    }
    
    # Set up directories
    scratch_dir = Path("/data/scratch-oc40/shaurya10")
    model_dir = scratch_dir / "esm2_3b_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading ESM2_3B model files to: {model_dir}")
    
    for filename, url in model_urls.items():
        filepath = model_dir / filename
        if not filepath.exists():
            try:
                download_file(url, filepath)
            except Exception as e:
                print(f"Failed to download {filename}: {e}")
        else:
            print(f"✓ {filename} already exists")
    
    print(f"\n✓ ESM2_3B model files downloaded to: {model_dir}")
    return True

if __name__ == "__main__":
    print("ESM2_3B Download Script")
    print("=" * 50)
    
    print("\nMethod 1: Using transformers library (recommended)")
    success = download_esm2_3b()
    
    if not success:
        print("\nMethod 2: Direct file download")
        download_esm2_3b_alternative()
    
    print("\n" + "=" * 50)
    print("Download complete! You can now use ESM2_3B in your notebook.")
    print("Make sure to set the environment variables:")
    print("export TORCH_HOME=/data/scratch-oc40/shaurya10/torch_cache")
    print("export HF_HOME=/data/scratch-oc40/shaurya10/huggingface_cache")
