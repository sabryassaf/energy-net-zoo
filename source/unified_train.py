#!/usr/bin/env python3
"""
Unified ISO Agent Training Script

Single algorithm training with automatic model organization and PCS policy integration.
This script trains one or more OmniSafe algorithms with a specific PCS policy type.

Features:
- Model organization integration
- PCS policy configuration (static, responsive, pretrained)
- Duplicate detection and prevention
- SLURM script generation
- Comprehensive logging

Usage:
    python source/unified_train.py --omnisafe-algos PPOLag --pcs-policy-type responsive
    python source/unified_train.py --omnisafe-algos PPOLag CPO --pcs-policy-type pretrained --pcs-model-path path/to/model.zip
    python source/unified_train.py --omnisafe-algos PPOLag --pcs-policy-type static --slurm
"""

import os
import argparse
import subprocess
from pathlib import Path
import time
import sys
import json
from datetime import datetime
from typing import List, Dict, Any

# Add source directory to path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))

from model_organizer import get_organizer, check_for_existing_model

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default OmniSafe algorithms
DEFAULT_ALGORITHMS = ['PPOLag', 'CPO', 'FOCOPS', 'CUP', 'PPOSaute']

def generate_slurm_script(args_dict):
    """Generate SLURM script for training job."""
    algo_str = "_".join(args_dict['omnisafe_algos']) if len(args_dict['omnisafe_algos']) <= 3 else "multi"
    script_name = f"slurm_train_{algo_str}_{args_dict['pcs_policy_type']}.sbatch"
    
    algo_list = ' '.join(args_dict['omnisafe_algos'])
    
    slurm_script_content = f"""#!/bin/bash
#SBATCH --job-name=unified_train_iso
#SBATCH --output=logs/unified_train_%j.out
#SBATCH --error=logs/unified_train_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G

echo "=== Unified ISO Agent Training Job ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""

# Activate conda environment
source ~/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate energy-net-zoo1

# Verify environment
echo "Python version: $(python --version)"
echo "Working directory: $(pwd)"
echo ""

# Check GPU availability
echo "=== GPU Check ==="
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Info:"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
    echo ""
fi

# Check PyTorch CUDA compatibility
CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")
echo "CUDA available: $CUDA_AVAILABLE"

if [ "$CUDA_AVAILABLE" = "True" ]; then
    echo "GPU training enabled"
    CUDA_FLAG="--use-cuda"
else
    echo "GPU not available - CPU training will be used"
    CUDA_FLAG=""
fi
echo ""

# Ensure we're in the project directory and set PYTHONPATH
cd /home/sleemann/energy-net-zoo
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=== Training Parameters ==="
echo "Algorithms: {algo_list}"
echo "PCS Policy Type: {args_dict['pcs_policy_type']}"
echo "Total Steps: {args_dict['total_steps']}"
echo "Cost Threshold: {args_dict['cost_threshold']}"
echo ""

# Run the unified training script
python3 {Path(__file__).resolve()} \\
    --omnisafe-algos {algo_list} \\
    --total-steps {args_dict['total_steps']} \\
    --cost-threshold {args_dict['cost_threshold']} \\
    --pcs-policy-type {args_dict['pcs_policy_type']} \\
    $CUDA_FLAG"""

    if args_dict['pcs_policy_type'] == 'responsive':
        slurm_script_content += f""" \\
    --charge-threshold {args_dict['charge_threshold']} \\
    --discharge-threshold {args_dict['discharge_threshold']}"""
    elif args_dict['pcs_policy_type'] == 'pretrained':
        slurm_script_content += f" \\\n    --pcs-model-path {args_dict['pcs_model_path']}"

    slurm_script_content += f"""

exit_code=$?

echo ""
echo "=== Unified Training Job Complete ==="
echo "Exit code: $exit_code"
echo "End time: $(date)"

if [ $exit_code -eq 0 ]; then
    echo "Training completed successfully"
else
    echo "Training failed with exit code: $exit_code"
    echo "Check the logs for details"
fi

exit $exit_code
"""

    script_path = PROJECT_ROOT / script_name
    with open(script_path, "w") as f:
        f.write(slurm_script_content)
        
    return script_path

def train_single_algorithm(algorithm: str, args) -> str:
    """Train a single algorithm with OmniSafe."""
    print(f"Training {algorithm} with {args.pcs_policy_type} PCS policy...")
    
    # Import OmniSafe components and register environments
    print("Attempting to import OmniSafe and register environments...")
    print(f"Python executable: {sys.executable}")
    print(f"Working directory: {os.getcwd()}")
    
    try:
        # First register the SafeISO environment
        from omniSafe_utils.omniSafe_env_register import SafeISOCMDP, make_omnisafe_iso_env
        from omniSafe_utils.responsive_pcs_policy import ResponsivePCSPolicy
        print("SafeISO environment registered successfully")
        
        # Import OmniSafe Agent wrapper (0.5.0 API)
        import omnisafe
        from omnisafe import Agent
        print(f"OmniSafe imported successfully: {omnisafe.__version__}")
    except ImportError as e:
        print(f"ERROR: OmniSafe not available. Import error: {e}")
        print("ERROR: Training cannot proceed without OmniSafe. Exiting.")
        exit(1)

    # Verify algorithm is supported
    all_algorithms = omnisafe.ALGORITHMS['all']
    if algorithm not in all_algorithms:
        print(f"Unknown algorithm: {algorithm}")
        print(f"   Available algorithms: {all_algorithms}")
        exit(1)

    # Prepare PCS policy configuration for the wrapper
    pcs_policy_config = None
    if args.pcs_policy_type == 'responsive':
        # Validate responsive PCS parameters
        if not hasattr(args, 'charge_threshold') or not hasattr(args, 'discharge_threshold'):
            raise ValueError("Responsive PCS policy requires --charge-threshold and --discharge-threshold parameters")
        if args.charge_threshold <= 0 or args.discharge_threshold <= 0:
            raise ValueError("PCS thresholds must be positive values")
        if args.charge_threshold >= args.discharge_threshold:
            raise ValueError("Charge threshold must be less than discharge threshold")
            
        pcs_policy_config = {
            'charge_threshold': args.charge_threshold,
            'discharge_threshold': args.discharge_threshold,
        }
    elif args.pcs_policy_type == 'pretrained':
        # Validate pretrained PCS model path
        if not hasattr(args, 'pcs_model_path') or not args.pcs_model_path:
            raise ValueError("Pretrained PCS policy requires --pcs-model-path parameter")
        
        from pathlib import Path
        pcs_model_file = Path(args.pcs_model_path)
        if not pcs_model_file.exists():
            raise FileNotFoundError(f"Pretrained PCS model not found: {args.pcs_model_path}")
        
        print(f"Validated pretrained PCS model: {args.pcs_model_path}")

    # Prepare OmniSafe configuration - include environment config
    custom_cfgs = {
        'seed': 42,  # Required by OmniSafe
        'train_cfgs': {
            'total_steps': args.total_steps,
            'device': 'cuda:0' if args.use_cuda else 'cpu',
        },
    }

    print(f"Configured {args.pcs_policy_type} PCS policy for training:")
    if args.pcs_policy_type == 'responsive':
        print(f"   Charge Threshold: {args.charge_threshold}")
        print(f"   Discharge Threshold: {args.discharge_threshold}")
    elif args.pcs_policy_type == 'pretrained':
        print(f"   PCS Model Path: {args.pcs_model_path}")

    # Add lagrange_cfgs ONLY for algorithms that support it (PPOLag)
    if algorithm == 'PPOLag':
        custom_cfgs['lagrange_cfgs'] = {
            'cost_limit': args.cost_threshold,
        }
        print(f"Added Lagrangian configuration for {algorithm}")
    else:
        print(f"Algorithm {algorithm} does not use Lagrangian constraints")

    # Store PCS policy metadata for model organization
    pcs_policy_metadata = {
        'pcs_policy_type': args.pcs_policy_type
    }

    if args.pcs_policy_type == 'responsive':
        pcs_policy_metadata.update({
            'charge_threshold': args.charge_threshold,
            'discharge_threshold': args.discharge_threshold,
        })
    elif args.pcs_policy_type == 'pretrained':
        pcs_policy_metadata['pcs_model_path'] = args.pcs_model_path
    
    # Train the model using OmniSafe 0.5.0 API
    try:
        # Initialize the algorithm - use env_id and let OmniSafe create the environment
        print(f"Starting {algorithm} training...")
        
        # Enforce CUDA requirements if requested
        if args.use_cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA training requested (--use-cuda) but CUDA is not available. Remove --use-cuda flag to use CPU.")
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        
        # Create agent with env_id (OmniSafe will create the environment automatically)
        # The environment parameters will be handled by the registered environment
        agent = Agent(
            algo=algorithm,
            env_id='SafeISO-v0',  # Use environment ID
            custom_cfgs=custom_cfgs
        )
        
        print(f"Algorithm initialized: {algorithm}")
        print(f"Training configuration:")
        print(f"   Environment: SafeISO-v0")
        print(f"   Total steps: {args.total_steps}")
        print(f"   Cost threshold: {args.cost_threshold}")
        print(f"   Device: {'CUDA' if args.use_cuda else 'CPU'}")
        
        # Train the agent
        print("Starting training process...")
        agent.learn()
        
        # OmniSafe automatically saves models during training
        # The model is saved in: ./runs/{algorithm}-{env_id}/seed-{seed}-{timestamp}/
        print(f"Training completed successfully")
        
        # Find the automatically saved model - ENFORCE MODEL EXISTS
        import glob
        runs_pattern = f"./runs/{algorithm}-*SafeISO*"
        matching_runs = glob.glob(runs_pattern)
        
        if not matching_runs:
            raise FileNotFoundError(f"No training run directories found with pattern: {runs_pattern}. Training may have failed.")
        
        # Get the most recent run directory
        latest_run = max(matching_runs, key=os.path.getctime)
        print(f"Found training run directory: {latest_run}")
        
        # Look for model files in the torch_save subdirectory
        model_files = glob.glob(os.path.join(latest_run, "*/torch_save/epoch-*.pt"))
        
        if not model_files:
            raise FileNotFoundError(f"No model files found in {latest_run}/*/torch_save/. Training may have failed to save models.")
        
        latest_model = max(model_files, key=os.path.getctime)
        print(f"Found saved model: {latest_model}")
        
        # Verify model file exists and has reasonable size
        from pathlib import Path
        model_path = Path(latest_model)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file disappeared: {latest_model}")
        if model_path.stat().st_size < 1000:  # Less than 1KB is suspicious
            raise ValueError(f"Model file suspiciously small ({model_path.stat().st_size} bytes): {latest_model}")
        
        # Organize the trained model - ENFORCE SUCCESS
        print(f"Organizing trained model...")
        organizer = get_organizer()
        try:
            organized_path = organizer.organize_trained_model(
                original_model_path=latest_model,
                algorithm=algorithm,
                training_method='omnisafe_train',
                training_config={
                    **custom_cfgs,
                    'cost_threshold': args.cost_threshold,
                    'total_steps': args.total_steps,
                    'pcs_policy_type': args.pcs_policy_type,
                    **pcs_policy_metadata
                },
                model_metadata={
                    **pcs_policy_metadata,
                    'cost_threshold': args.cost_threshold,
                    'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
                }
            )
        except Exception as e:
            raise RuntimeError(f"Failed to organize trained model: {e}")
        
        print(f"Model organized successfully to: {organized_path}")
        return organized_path
        
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

def main():
    parser = argparse.ArgumentParser(description="Unified ISO Agent Training")
    
    parser.add_argument("--omnisafe-algos", nargs="+", default=DEFAULT_ALGORITHMS,
                       help="OmniSafe algorithms to train")
    parser.add_argument("--total-steps", type=int, default=100000,
                       help="Total training steps")
    parser.add_argument("--cost-threshold", type=float, default=25.0,
                       help="Cost threshold for safe RL")
    parser.add_argument("--pcs-policy-type", choices=['static', 'responsive', 'pretrained'],
                       default='static', help="PCS policy type")
    parser.add_argument("--charge-threshold", type=float, default=3.0,
                       help="Charge threshold for responsive PCS")
    parser.add_argument("--discharge-threshold", type=float, default=7.0,
                       help="Discharge threshold for responsive PCS")
    parser.add_argument("--pcs-model-path", type=str,
                       help="Path to pretrained PCS model")
    parser.add_argument("--use-cuda", action="store_true",
                       help="Use CUDA for training")
    parser.add_argument("--slurm", action="store_true",
                       help="Generate SLURM script instead of training")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.pcs_policy_type == 'responsive':
        if not hasattr(args, 'charge_threshold') or not hasattr(args, 'discharge_threshold'):
            parser.error("--charge-threshold and --discharge-threshold required for responsive PCS")
    elif args.pcs_policy_type == 'pretrained':
        if not args.pcs_model_path:
            parser.error("--pcs-model-path required for pretrained PCS")
    
    # Generate SLURM script if requested
    if args.slurm:
        args_dict = vars(args)
        script_path = generate_slurm_script(args_dict)
        print(f"SLURM script generated: {script_path}")
        print(f"Submit with: sbatch {script_path}")
        return
    
    # Train each algorithm
    trained_models = []
    for algorithm in args.omnisafe_algos:
        model_path = train_single_algorithm(algorithm, args)
        if model_path:
            trained_models.append(model_path)
    
    print(f"\nTraining complete! {len(trained_models)} models trained:")
    for model_path in trained_models:
        print(f"   {model_path}")

if __name__ == "__main__":
    main() 