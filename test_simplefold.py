#!/usr/bin/env python3
"""
Test SimpleFold without pLDDT to avoid download issues
"""

import sys
import os
from pathlib import Path

# Add the simplefold source to Python path
sys.path.append(str(Path("./src/simplefold").resolve()))

def main():
    print("Testing SimpleFold without pLDDT...")
    
    # Create directories
    os.makedirs("/data/scratch-oc40/shaurya10/simplefold_artifacts", exist_ok=True)
    os.makedirs("/data/scratch-oc40/shaurya10/simplefold_outputs", exist_ok=True)
    
    try:
        from src.simplefold.wrapper import ModelWrapper, InferenceWrapper
        
        # Configuration
        simplefold_model = "simplefold_100M"
        backend = "torch"
        ckpt_dir = "/data/scratch-oc40/shaurya10/simplefold_artifacts"
        output_dir = "/data/scratch-oc40/shaurya10/simplefold_outputs"
        plddt = False  # Disable pLDDT
        num_steps = 20  # Very fast test
        
        # Example sequence
        aa_sequence = "GASKLRAVLEKLKLSRDDISTAAGMVKGVVDHLLLRLKCDSAFRGVGLLNTGSYYEHVKISAPNEFDVMFKLEVPRIQLEEYSNTRAYYFVKFKRNPKENPLSQFLEGEILSASKMLSKFRKIIKEEINDDTDVIMKRKRGGSPAVTLLISEKISVDITLALESKSSWPASTQEGLRIQNWLSAKVRKQLRLKPFYLVPKHAEETWRLSFSHIEKEILNNHGKSKTCCENKEEKCCRKDCLKLMKYLLEQLKERFKDKKHLDKFSSYHVKTAFFHVCTQNPQDSQWDRKDLGLCFDNCVTYFLQCLRTEKLENYFIPEFNLFSSNLIDKRSKEFLTKQIEYERNNEFPVFD"
        
        print(f"Testing with sequence length: {len(aa_sequence)}")
        
        # Initialize model wrapper
        print("Initializing model wrapper...")
        model_wrapper = ModelWrapper(
            simplefold_model=simplefold_model,
            ckpt_dir=ckpt_dir,
            plddt=plddt,
            backend=backend,
        )
        device = model_wrapper.device
        print(f"Using device: {device}")
        
        # Load folding model only (no pLDDT)
        print("Loading folding model...")
        folding_model = model_wrapper.from_pretrained_folding_model()
        print("✓ Folding model loaded successfully")
        
        # Initialize inference
        print("Setting up inference...")
        inference_wrapper = InferenceWrapper(
            output_dir=output_dir,
            prediction_dir=f"predictions_{simplefold_model}_{backend}",
            num_steps=num_steps,
            tau=0.05,
            nsample_per_protein=1,
            device=device,
            backend=backend
        )
        
        # Run prediction
        print("Running prediction...")
        batch, structure, record = inference_wrapper.process_input(aa_sequence)
        results = inference_wrapper.run_inference(
            batch,
            folding_model,
            None,  # No pLDDT model
            device=device,
        )
        
        # Save results
        print("Saving results...")
        save_paths = inference_wrapper.save_result(
            structure,
            record,
            results,
            out_name="test_prediction"
        )
        
        print(f"✓ Test completed successfully!")
        print(f"Results saved to: {save_paths}")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
