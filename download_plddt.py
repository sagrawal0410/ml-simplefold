#!/usr/bin/env python3
"""
Manual download script for pLDDT model
"""

import os
import requests
from tqdm import tqdm

def download_file(url, filepath):
    """Download a file with progress bar"""
    print(f"Downloading {url} to {filepath}")
    
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filepath, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=os.path.basename(filepath)) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    print(f"Download completed: {filepath}")
    print(f"File size: {os.path.getsize(filepath)} bytes")

if __name__ == "__main__":
    # pLDDT model URL
    plddt_url = "https://ml-site.cdn-apple.com/models/simplefold/plddt.ckpt"
    plddt_path = "/data/scratch-oc40/shaurya10/simplefold_artifacts/plddt.ckpt"
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(plddt_path), exist_ok=True)
    
    try:
        download_file(plddt_url, plddt_path)
        print("pLDDT model downloaded successfully!")
    except Exception as e:
        print(f"Download failed: {e}")
        print("You can run the notebook without pLDDT (set plddt=False)")
