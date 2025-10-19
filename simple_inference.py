#!/usr/bin/env python3
"""
Simplified SimpleFold inference without ESM2 to avoid disk quota issues
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add the simplefold source to Python path
sys.path.append(str(Path("./src/simplefold").resolve()))

# Set cache directories to scratch space
os.environ['TORCH_HOME'] = '/data/scratch-oc40/shaurya10/torch_cache'
os.environ['HF_HOME'] = '/data/scratch-oc40/shaurya10/huggingface_cache'

def run_simplefold_without_esm():
    """Run SimpleFold prediction without ESM2 to avoid download issues"""
    
    print("Running SimpleFold without ESM2 (to avoid disk quota issues)...")
    
    # Create directories
    os.makedirs("/data/scratch-oc40/shaurya10/simplefold_artifacts", exist_ok=True)
    os.makedirs("/data/scratch-oc40/shaurya10/simplefold_outputs", exist_ok=True)
    os.makedirs("/data/scratch-oc40/shaurya10/torch_cache", exist_ok=True)
    
    try:
        from src.simplefold.wrapper import ModelWrapper
        
        # Configuration
        simplefold_model = "simplefold_100M"
        backend = "torch"
        ckpt_dir = "/data/scratch-oc40/shaurya10/simplefold_artifacts"
        output_dir = "/data/scratch-oc40/shaurya10/simplefold_outputs"
        plddt = False  # Disable pLDDT
        num_steps = 50  # Fast execution
        
        # Example sequence
        aa_sequence = "GASKLRAVLEKLKLSRDDISTAAGMVKGVVDHLLLRLKCDSAFRGVGLLNTGSYYEHVKISAPNEFDVMFKLEVPRIQLEEYSNTRAYYFVKFKRNPKENPLSQFLEGEILSASKMLSKFRKIIKEEINDDTDVIMKRKRGGSPAVTLLISEKISVDITLALESKSSWPASTQEGLRIQNWLSAKVRKQLRLKPFYLVPKHAEETWRLSFSHIEKEILNNHGKSKTCCENKEEKCCRKDCLKLMKYLLEQLKERFKDKKHLDKFSSYHVKTAFFHVCTQNPQDSQWDRKDLGLCFDNCVTYFLQCLRTEKLENYFIPEFNLFSSNLIDKRSKEFLTKQIEYERNNEFPVFD"
        
        print(f"Sequence length: {len(aa_sequence)}")
        
        # Initialize model wrapper
        print("Loading folding model...")
        model_wrapper = ModelWrapper(
            simplefold_model=simplefold_model,
            ckpt_dir=ckpt_dir,
            plddt=plddt,
            backend=backend,
        )
        device = model_wrapper.device
        print(f"Using device: {device}")
        
        # Load folding model
        folding_model = model_wrapper.from_pretrained_folding_model()
        print("✓ Folding model loaded")
        
        # Create a simple inference without ESM
        print("Running prediction (simplified version)...")
        
        # Import the necessary modules for direct inference
        from src.simplefold.processor.protein_processor import ProteinProcessor
        from src.simplefold.model.simplefold import SimpleFold
        
        # Create processor
        processor = ProteinProcessor()
        
        # Process the sequence
        batch = processor.process_sequence(aa_sequence)
        
        # Move to device
        if hasattr(batch, 'to'):
            batch = batch.to(device)
        
        # Run inference
        with torch.no_grad():
            # Simple forward pass without ESM
            results = folding_model(batch)
        
        print("✓ Prediction completed!")
        print("Note: This is a simplified version without ESM2 embeddings.")
        print("For full functionality, you would need to download ESM2 to scratch space.")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    import torch
    success = run_simplefold_without_esm()
    sys.exit(0 if success else 1)
