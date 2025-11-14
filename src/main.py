#!/usr/bin/env python3
"""
Main script to orchestrate training and testing for ELL715 Assignment-5.
"""

import os
import subprocess

def run_command(cmd):
    """Run a shell command."""
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, executable='/bin/zsh')

def main():
    print("Starting ELL715 Assignment-5 Pipeline")

    # Ensure directories exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # Part-1: Viola-Jones
    print("\n=== Part-1: Viola-Jones Face Detector ===")
    print("1. Generating dataset...")
    run_command("cd src && python3 dataset_gen.py")

    print("2. Training Viola-Jones...")
    run_command("cd src && python3 train_vj.py")

    print("3. Testing Viola-Jones...")
    run_command("cd src && python3 test_vj.py")

    # Part-2: Face Identification (Bonus)
    print("\n=== Part-2: Face Identification (Bonus) ===")
    print("4. Comparing EigenFaces vs Wavelets...")
    run_command("cd src && python3 compare_identification.py")

    print("\nPipeline complete. Check results/ for outputs.")

if __name__ == "__main__":
    main()
