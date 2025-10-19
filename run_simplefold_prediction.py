#!/usr/bin/env python3
"""
SimpleFold Protein Structure Prediction Script
Converted from sample.ipynb for easier execution on slurm-login cluster
"""

import sys
import os
import numpy as np
from math import pow
import py3Dmol
from pathlib import Path
from io import StringIO
from Bio.PDB import PDBIO
from Bio.PDB import MMCIFParser, Superimposer

# Add the simplefold source to Python path
sys.path.append(str(Path("./src/simplefold").resolve()))

def main():
    print("=" * 60)
    print("SimpleFold Protein Structure Prediction")
    print("=" * 60)
    
    # Example amino acid sequences
    example_sequences = {
        "7ftv_A": "GASKLRAVLEKLKLSRDDISTAAGMVKGVVDHLLLRLKCDSAFRGVGLLNTGSYYEHVKISAPNEFDVMFKLEVPRIQLEEYSNTRAYYFVKFKRNPKENPLSQFLEGEILSASKMLSKFRKIIKEEINDDTDVIMKRKRGGSPAVTLLISEKISVDITLALESKSSWPASTQEGLRIQNWLSAKVRKQLRLKPFYLVPKHAEETWRLSFSHIEKEILNNHGKSKTCCENKEEKCCRKDCLKLMKYLLEQLKERFKDKKHLDKFSSYHVKTAFFHVCTQNPQDSQWDRKDLGLCFDNCVTYFLQCLRTEKLENYFIPEFNLFSSNLIDKRSKEFLTKQIEYERNNEFPVFD",
        "8cny_A": "MGPSLDFALSLLRRNIRQVQTDQGHFTMLGVRDRLAVLPRHSQPGKTIWVEHKLINILDAVELVDEQGVNLELTLVTLDTNEKFRDITKFIPENISAASDATLVINTEHMPSMFVPVGDVVQYGFLNLSGKPTHRTMMYNFPTKAGQCGGVVTSVGKVIGIHIGGNGRQGFCAGLKRSYFAS",
        "8g8r_A": "GTVNWSVEDIVKGINSNNLESQLQATQAARKLLSREKQPPIDNIIRAGLIPKFVSFLGKTDCSPIQFESAWALTNIASGTSEQTKAVVDGGAIPAFISLLASPHAHISEQAVWALGNIAGDGSAFRDLVIKHGAIDPLLALLAVPDLSTLACGYLRNLTWTLSNLCRNKNPAPPLDAVEQILPTLVRLLHHNDPEVLADSCWAISYLTDGPNERIEMVVKKGVVPQLVKLLGATELPIVTPALRAIGNIVTGTDEQTQKVIDAGALAVFPSLLTNPKTNIQKEATWTMSNITAGRQDQIQQVVNHGLVPFLVGVLSKADFKTQKEAAWAITNYTSGGTVEQIVYLVHCGIIEPLMNLLSAKDTKIIQVILDAISNIFQAAEKLGETEKLSIMIEECGGLDKIEALQRHENESVYKASLNLIEKYFS",
        "8i85_A": "MGILQANRVLLSRLLPGVEPEGLTVRHGQFHQVVIASDRVVCLPRTAAAAARLPRRAAVMRVLAGLDLGCRTPRPLCEGSLPFLVLSRVPGAPLEADALEDSKVAEVVAAQYVTLLSGLASAGADEKVRAALPAPQGRWRQFAADVRAELFPLMSDGGCRQAERELAALDSLPDITEAVVHGNLGAENVLWVRDDGLPRLSGVIDWDEVSIGDPAEDLAAIGAGYGKDFLDQVLTLGGWSDRRMATRIATIRATFALQQALSACRDGDEEELADGLTGYR",
    }
    
    # Configuration
    seq_id = "7ftv_A"  # choose from example_sequences
    aa_sequence = example_sequences[seq_id]
    print(f"Predicting structure for {seq_id} with {len(aa_sequence)} amino acids.")
    
    # Model configuration
    simplefold_model = "simplefold_3B"  # choose from 100M, 360M, 700M, 1.1B, 1.6B, 3B
    backend = "torch"  # choose from ["mlx", "torch"] - using torch for better compatibility
    ckpt_dir = "artifacts"
    output_dir = "artifacts"
    prediction_dir = f"predictions_{simplefold_model}_{backend}"
    output_name = f"{seq_id}"
    num_steps = 500  # number of inference steps for flow-matching
    tau = 0.05  # stochasticity scale
    plddt = True  # whether to use pLDDT confidence module
    nsample_per_protein = 1  # number of samples per protein
    
    print(f"Model: {simplefold_model}")
    print(f"Backend: {backend}")
    print(f"Number of steps: {num_steps}")
    print(f"Tau: {tau}")
    print(f"pLDDT: {plddt}")
    print(f"Samples per protein: {nsample_per_protein}")
    
    try:
        # Import SimpleFold modules
        print("\nImporting SimpleFold modules...")
        from src.simplefold.wrapper import ModelWrapper, InferenceWrapper
        
        # Initialize the folding model and pLDDT model
        print("Initializing model wrapper...")
        model_wrapper = ModelWrapper(
            simplefold_model=simplefold_model,
            ckpt_dir=ckpt_dir,
            plddt=plddt,
            backend=backend,
        )
        device = model_wrapper.device
        print(f"Using device: {device}")
        
        print("Loading folding model...")
        folding_model = model_wrapper.from_pretrained_folding_model()
        
        print("Loading pLDDT model...")
        plddt_model = model_wrapper.from_pretrained_plddt_model()
        
        # Initialize the inference module with inference configurations
        print("Initializing inference wrapper...")
        inference_wrapper = InferenceWrapper(
            output_dir=output_dir,
            prediction_dir=prediction_dir,
            num_steps=num_steps,
            tau=tau,
            nsample_per_protein=nsample_per_protein,
            device=device,
            backend=backend
        )
        
        # Process input sequence and run inference
        print("Processing input sequence...")
        batch, structure, record = inference_wrapper.process_input(aa_sequence)
        
        print("Running inference...")
        results = inference_wrapper.run_inference(
            batch,
            folding_model,
            plddt_model,
            device=device,
        )
        
        print("Saving results...")
        save_paths = inference_wrapper.save_result(
            structure,
            record,
            results,
            out_name=output_name
        )
        
        print(f"Results saved to: {save_paths}")
        
        # Calculate TM-score if ground truth is available
        if os.path.exists(f"assets/{seq_id}.cif"):
            print("\nCalculating TM-score with ground truth...")
            try:
                tm_score, rmsd = calculate_tm_score_with_gt(
                    f"assets/{seq_id}.cif", 
                    save_paths[0]
                )
                print(f"TM-score (0-1, higher is better): {tm_score:.3f}")
                print(f"RMSD (lower is better): {rmsd:.3f}")
            except Exception as e:
                print(f"Could not calculate TM-score: {e}")
        
        print("\n" + "=" * 60)
        print("SimpleFold prediction completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

def calculate_tm_score_with_gt(gt_path, pred_path):
    """Calculate TM-score between ground truth and predicted structure"""
    parser = MMCIFParser(QUIET=True)
    
    # Load two structures
    struct1 = parser.get_structure("ref", gt_path)
    struct2 = parser.get_structure("prd", pred_path)
    
    # Select CA atoms for alignment
    atoms1 = [a for a in struct1.get_atoms() if a.get_id() == 'CA']
    atoms2 = [a for a in struct2.get_atoms() if a.get_id() == 'CA']
    
    if len(atoms1) != len(atoms2):
        raise ValueError(f"Length mismatch: GT={len(atoms1)}, Pred={len(atoms2)}")
    
    # Superimpose
    sup = Superimposer()
    sup.set_atoms(atoms1, atoms2)
    sup.apply(struct2.get_atoms())
    
    # Calculate TM-score
    coords1 = np.array([a.coord for a in atoms1])
    coords2 = np.array([a.coord for a in atoms2])
    tm_score = calculate_tm_score(coords1, coords2)
    
    return tm_score, sup.rms

def calculate_tm_score(coords1, coords2, L_target=None):
    """
    Compute TM-score for two aligned coordinate sets (numpy arrays).
    
    coords1, coords2: Nx3 numpy arrays (aligned atomic coordinates, e.g. CA atoms)
    L_target: length of target protein (default = len(coords1))
    """
    assert coords1.shape == coords2.shape, "Aligned coords must have same shape"
    N = coords1.shape[0]

    if L_target is None:
        L_target = N

    # distances between aligned atoms
    dists = np.linalg.norm(coords1 - coords2, axis=1)

    # scaling factor d0
    d0 = 1.24 * pow(L_target - 15, 1/3) - 1.8
    if d0 < 0.5:
        d0 = 0.5  # safeguard, as in TM-align

    # TM-score
    score = np.sum(1.0 / (1.0 + (dists/d0)**2)) / L_target
    return score

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
