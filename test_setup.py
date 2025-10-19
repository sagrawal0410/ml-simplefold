#!/usr/bin/env python3
"""
Test script to verify SimpleFold setup
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
        return False
    
    try:
        import torch
        print(f"✓ torch imported successfully (version: {torch.__version__})")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA device count: {torch.cuda.device_count()}")
    except ImportError as e:
        print(f"✗ torch import failed: {e}")
        return False
    
    try:
        import py3Dmol
        print("✓ py3Dmol imported successfully")
    except ImportError as e:
        print(f"✗ py3Dmol import failed: {e}")
        return False
    
    try:
        from Bio.PDB import PDBIO, MMCIFParser, Superimposer
        print("✓ BioPython imported successfully")
    except ImportError as e:
        print(f"✗ BioPython import failed: {e}")
        return False
    
    # Test SimpleFold imports
    sys.path.append(str(Path("./src/simplefold").resolve()))
    
    try:
        from src.simplefold.wrapper import ModelWrapper, InferenceWrapper
        print("✓ SimpleFold wrapper imported successfully")
    except ImportError as e:
        print(f"✗ SimpleFold wrapper import failed: {e}")
        return False
    
    return True

def test_file_structure():
    """Test if required files and directories exist"""
    print("\nTesting file structure...")
    
    required_files = [
        "src/simplefold/__init__.py",
        "src/simplefold/wrapper.py",
        "configs/model/architecture/foldingdit_3B.yaml",
        "artifacts/simplefold_3B.ckpt",
        "assets/7ftv_A.cif"
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path} exists")
        else:
            print(f"✗ {file_path} missing")
            all_exist = False
    
    return all_exist

def test_environment():
    """Test environment variables and paths"""
    print("\nTesting environment...")
    
    # Check Python path
    python_path = sys.executable
    print(f"Python executable: {python_path}")
    
    # Check current directory
    cwd = os.getcwd()
    print(f"Current directory: {cwd}")
    
    # Check if we're in the right directory
    if "ml-simplefold" in cwd:
        print("✓ Running from ml-simplefold directory")
    else:
        print("✗ Not running from ml-simplefold directory")
        return False
    
    return True

def main():
    print("=" * 60)
    print("SimpleFold Setup Test")
    print("=" * 60)
    
    tests = [
        ("Environment", test_environment),
        ("File Structure", test_file_structure),
        ("Imports", test_imports),
    ]
    
    all_passed = True
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if not test_func():
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests passed! SimpleFold setup is ready.")
    else:
        print("✗ Some tests failed. Please check the setup.")
    print("=" * 60)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
