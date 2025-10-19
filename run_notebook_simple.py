#!/usr/bin/env python3
"""
Simple script to run SimpleFold prediction without installing packages
This uses the existing environment and just runs the prediction directly
"""

import sys
import os
from pathlib import Path

# Add the simplefold source to Python path
sys.path.append(str(Path("./src/simplefold").resolve()))

def main():
    print("SimpleFold Interactive Runner")
    print("=" * 40)
    
    # Check if we can import the required modules
    try:
        import numpy as np
        print("✓ numpy available")
    except ImportError:
        print("✗ numpy not available - installing...")
        os.system("python -m pip install numpy --break-system-packages")
        import numpy as np
    
    try:
        import torch
        print("✓ torch available")
    except ImportError:
        print("✗ torch not available - installing...")
        os.system("python -m pip install torch --break-system-packages")
        import torch
    
    try:
        import py3Dmol
        print("✓ py3Dmol available")
    except ImportError:
        print("✗ py3Dmol not available - installing...")
        os.system("python -m pip install py3Dmol --break-system-packages")
        import py3Dmol
    
    try:
        from Bio.PDB import PDBIO, MMCIFParser, Superimposer
        print("✓ BioPython available")
    except ImportError:
        print("✗ BioPython not available - installing...")
        os.system("python -m pip install biopython --break-system-packages")
        from Bio.PDB import PDBIO, MMCIFParser, Superimposer
    
    # Try to import SimpleFold
    try:
        from src.simplefold.wrapper import ModelWrapper, InferenceWrapper
        print("✓ SimpleFold available")
    except ImportError as e:
        print(f"✗ SimpleFold import failed: {e}")
        print("This might be due to missing dependencies. Let's try to install them...")
        return 1
    
    # Example sequence
    example_sequences = {
        "7ftv_A": "GASKLRAVLEKLKLSRDDISTAAGMVKGVVDHLLLRLKCDSAFRGVGLLNTGSYYEHVKISAPNEFDVMFKLEVPRIQLEEYSNTRAYYFVKFKRNPKENPLSQFLEGEILSASKMLSKFRKIIKEEINDDTDVIMKRKRGGSPAVTLLISEKISVDITLALESKSSWPASTQEGLRIQNWLSAKVRKQLRLKPFYLVPKHAEETWRLSFSHIEKEILNNHGKSKTCCENKEEKCCRKDCLKLMKYLLEQLKERFKDKKHLDKFSSYHVKTAFFHVCTQNPQDSQWDRKDLGLCFDNCVTYFLQCLRTEKLENYFIPEFNLFSSNLIDKRSKEFLTKQIEYERNNEFPVFD",
    }
    
    seq_id = "7ftv_A"
    aa_sequence = example_sequences[seq_id]
    print(f"\nPredicting structure for {seq_id} with {len(aa_sequence)} amino acids.")
    
    # Configuration for fast execution
    simplefold_model = "simplefold_100M"
    backend = "torch"
    ckpt_dir = "artifacts"
    output_dir = "artifacts"
    prediction_dir = f"predictions_{simplefold_model}_{backend}"
    output_name = f"{seq_id}"
    num_steps = 50  # Very fast execution
    tau = 0.05
    plddt = True
    nsample_per_protein = 1
    
    print(f"Model: {simplefold_model}")
    print(f"Backend: {backend}")
    print(f"Steps: {num_steps}")
    
    try:
        # Initialize model wrapper
        print("\nInitializing model...")
        model_wrapper = ModelWrapper(
            simplefold_model=simplefold_model,
            ckpt_dir=ckpt_dir,
            plddt=plddt,
            backend=backend,
        )
        device = model_wrapper.device
        print(f"Using device: {device}")
        
        # Load models
        print("Loading folding model...")
        folding_model = model_wrapper.from_pretrained_folding_model()
        
        print("Loading pLDDT model...")
        plddt_model = model_wrapper.from_pretrained_plddt_model()
        
        # Initialize inference
        print("Setting up inference...")
        inference_wrapper = InferenceWrapper(
            output_dir=output_dir,
            prediction_dir=prediction_dir,
            num_steps=num_steps,
            tau=tau,
            nsample_per_protein=nsample_per_protein,
            device=device,
            backend=backend
        )
        
        # Run prediction
        print("Running prediction...")
        batch, structure, record = inference_wrapper.process_input(aa_sequence)
        results = inference_wrapper.run_inference(
            batch,
            folding_model,
            plddt_model,
            device=device,
        )
        
        # Save results
        print("Saving results...")
        save_paths = inference_wrapper.save_result(
            structure,
            record,
            results,
            out_name=output_name
        )
        
        print(f"✓ Prediction completed! Results saved to: {save_paths}")
        
        # Try to visualize
        try:
            print("\nOpening visualization...")
            pdb_path = save_paths[0]
            view = py3Dmol.view(query=pdb_path)
            view.setStyle({'cartoon':{'color':'spectrum'}})
            view.zoomTo()
            view.show()
            print("✓ Visualization displayed")
        except Exception as e:
            print(f"Visualization failed: {e}")
        
        return 0
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
