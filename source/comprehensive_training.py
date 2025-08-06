#!/usr/bin/env python3
"""
Comprehensive ISO Agent Training Script

This script trains all OmniSafe algorithms using all 3 PCS policy types:
1. Static PCS (baseline - does nothing)
2. Responsive PCS (rule-based intelligent policy)  
3. Pretrained PCS (using existing trained PCS models)

Features:
- Automatic model organization with PCS policy info in filenames
- SLURM batch job generation and submission
- Duplicate detection to avoid retraining
- Comprehensive logging and progress tracking

Usage:
    python source/comprehensive_training.py --slurm  # Submit all training jobs
    python source/comprehensive_training.py --dry-run  # Preview what would be trained
    python source/comprehensive_training.py --local  # Run locally (not recommended)
"""

import os
import argparse
import subprocess
from pathlib import Path
import time
import sys
import json
from typing import List, Dict, Any

# Add source directory to path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))

from model_organizer import get_organizer, check_for_existing_model

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default OmniSafe algorithms
DEFAULT_ALGORITHMS = ['PPOLag', 'CPO', 'FOCOPS', 'CUP', 'PPOSaute']

# PCS Policy configurations
PCS_POLICIES = {
    'static': {
        'type': 'static',
        'description': 'Baseline - PCS does nothing',
        'args': []
    },
    'responsive_conservative': {
        'type': 'responsive',
        'description': 'Conservative responsive policy',
        'args': ['--charge-threshold', '2.0', '--discharge-threshold', '8.0']
    },
    'responsive_default': {
        'type': 'responsive', 
        'description': 'Default responsive policy',
        'args': ['--charge-threshold', '3.0', '--discharge-threshold', '7.0']
    },
    'responsive_aggressive': {
        'type': 'responsive',
        'description': 'Aggressive responsive policy', 
        'args': ['--charge-threshold', '4.0', '--discharge-threshold', '6.0']
    }
}

# Available pretrained PCS models (to be discovered automatically)
def discover_pretrained_pcs_models():
    """Discover available pretrained PCS models."""
    pcs_models = []
    
    # Check trained_pcs_models directory
    pcs_models_dir = PROJECT_ROOT / "trained_pcs_models" / "models"
    if pcs_models_dir.exists():
        for setting_dir in pcs_models_dir.iterdir():
            if setting_dir.is_dir():
                for model_file in setting_dir.glob("*.zip"):
                    # Create meaningful name from setting and model file
                    model_key = f"pretrained_{setting_dir.name}_{model_file.stem}"
                    pcs_models.append({
                        'name': model_key,
                        'type': 'pretrained',
                        'description': f'Pretrained PCS from {setting_dir.name} ({model_file.name})',
                        'args': ['--pcs-model-path', str(model_file)],
                        'model_file': model_file.name,  # Add for reference
                        'setting': setting_dir.name    # Add for reference
                    })
    
    return pcs_models

def generate_training_combinations(algorithms: List[str], include_pretrained: bool = True) -> List[Dict[str, Any]]:
    """Generate all training combinations."""
    combinations = []
    
    # Add pretrained models to PCS policies
    all_pcs_policies = PCS_POLICIES.copy()
    if include_pretrained:
        pretrained_models = discover_pretrained_pcs_models()
        for model in pretrained_models:
            # Use the model's own name as the key for better identification
            policy_key = model['name']
            all_pcs_policies[policy_key] = model
    
    # Generate combinations
    for algorithm in algorithms:
        for pcs_key, pcs_config in all_pcs_policies.items():
            combinations.append({
                'algorithm': algorithm,
                'pcs_policy_key': pcs_key,
                'pcs_policy_type': pcs_config['type'],
                'pcs_description': pcs_config['description'],
                'pcs_args': pcs_config['args'],
                'job_name': f"{algorithm}_{pcs_key}"
            })
    
    return combinations

def check_existing_models(combinations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check which combinations already have trained models."""
    organizer = get_organizer()
    results = {
        'existing': [],
        'to_train': [],
        'total': len(combinations)
    }
    
    for combo in combinations:
        # Build training config for checking
        training_config = {
            'algorithm': combo['algorithm'],
            'total_steps': 100000,  # Updated default
            'cost_threshold': 25.0,  # Default
            'pcs_policy_type': combo['pcs_policy_type'],
            'use_cuda': True
        }
        
        # Add PCS-specific config
        if combo['pcs_policy_type'] == 'responsive':
            # Extract thresholds from args
            charge_threshold = 3.0
            discharge_threshold = 7.0
            for i, arg in enumerate(combo['pcs_args']):
                if arg == '--charge-threshold' and i + 1 < len(combo['pcs_args']):
                    charge_threshold = float(combo['pcs_args'][i + 1])
                elif arg == '--discharge-threshold' and i + 1 < len(combo['pcs_args']):
                    discharge_threshold = float(combo['pcs_args'][i + 1])
            
            training_config.update({
                'charge_threshold': charge_threshold,
                'discharge_threshold': discharge_threshold
            })
        elif combo['pcs_policy_type'] == 'pretrained':
            # Extract model path from args
            for i, arg in enumerate(combo['pcs_args']):
                if arg == '--pcs-model-path' and i + 1 < len(combo['pcs_args']):
                    training_config['pcs_model_path'] = combo['pcs_args'][i + 1]
                    break
        
        # Check if model exists
        existing_model = check_for_existing_model(combo['algorithm'], training_config)
        
        combo['training_config'] = training_config
        combo['existing_model'] = existing_model
        
        if existing_model:
            results['existing'].append(combo)
        else:
            results['to_train'].append(combo)
    
    return results

def generate_slurm_script(combination: Dict[str, Any], total_steps: int = 100000) -> Path:
    """Generate SLURM script for a single training combination."""
    
    job_name = combination['job_name']
    algorithm = combination['algorithm']
    pcs_args = combination['pcs_args']
    
    script_name = f"comprehensive_train_{job_name}.sbatch"
    script_path = PROJECT_ROOT / script_name
    
    # Build command arguments
    cmd_args = [
        '--omnisafe-algos', algorithm,
        '--total-steps', str(total_steps),
        '--cost-threshold', '25.0',
        '--pcs-policy-type', combination['pcs_policy_type']
    ]
    
    # Add PCS-specific arguments
    cmd_args.extend(pcs_args)
    
    # Format for shell script
    cmd_args_str = ' \\\n    '.join([f'"{arg}"' if ' ' in str(arg) else str(arg) for arg in cmd_args])
    
    slurm_content = f"""#!/bin/bash
#SBATCH --job-name=train_{job_name}
#SBATCH --output=logs/comprehensive_train_{job_name}_%j.out
#SBATCH --error=logs/comprehensive_train_{job_name}_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G

echo "=== Comprehensive ISO Agent Training ==="
echo "Job: {job_name}"
echo "Algorithm: {algorithm}"
echo "PCS Policy: {combination['pcs_description']}"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""

# Activate conda environment properly
source ~/.bashrc
source ~/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate energy-net-zoo1

# Verify environment and packages
echo "Python version: $(python3 --version)"
echo "Working directory: $(pwd)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Python path: $(which python3)"
echo ""

# Test OmniSafe availability
echo "=== Package Check ==="
python3 -c "
try:
    import omnisafe
    print('OmniSafe version:', omnisafe.__version__)
except ImportError as e:
    print('OmniSafe not available:', e)
    
try:
    import torch
    print('PyTorch version:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
except ImportError as e:
    print('PyTorch not available:', e)
    
try:
    import gymnasium
    print('Gymnasium available')
except ImportError as e:
    print('Gymnasium not available:', e)
" || echo "Python package check failed"
echo ""

# Check GPU
echo "=== GPU Check ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
else
    echo "nvidia-smi not available"
fi
echo ""

# Set environment
cd /home/sleemann/energy-net-zoo
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=== Training Configuration ==="
echo "Algorithm: {algorithm}"
echo "PCS Policy: {combination['pcs_policy_type']}"
echo "Description: {combination['pcs_description']}"
echo "Training Steps: {total_steps}"
echo ""

# Run training with python3
python3 source/unified_train.py \\
    {cmd_args_str}

exit_code=$?

echo ""
echo "=== Training Complete ==="
echo "Exit code: $exit_code"
echo "End time: $(date)"

if [ $exit_code -eq 0 ]; then
    echo "Training successful: {job_name}"
    
    # Show organized model info
    echo ""
    echo "=== Model Organization ==="
    python3 source/model_organizer.py --list --algorithm {algorithm} | tail -5
else
    echo "Training failed: {job_name}"
fi

exit $exit_code
"""
    
    with open(script_path, 'w') as f:
        f.write(slurm_content)
    
    return script_path

def submit_slurm_jobs(combinations: List[Dict[str, Any]], dry_run: bool = False) -> List[str]:
    """Submit SLURM jobs for training combinations."""
    
    submitted_jobs = []
    script_paths_to_cleanup = []
    
    for combo in combinations:
        script_path = generate_slurm_script(combo)
        script_paths_to_cleanup.append(script_path)
        
        if dry_run:
            print(f"📋 Would submit: {combo['job_name']}")
            print(f"   Script: {script_path}")
            print(f"   Description: {combo['pcs_description']}")
            continue
        
        try:
            result = subprocess.run(['sbatch', str(script_path)], 
                                  capture_output=True, text=True, check=True)
            job_id = result.stdout.strip().split()[-1]
            submitted_jobs.append({
                'job_id': job_id,
                'job_name': combo['job_name'],
                'script_path': str(script_path)
            })
            print(f"Submitted {combo['job_name']}: Job ID {job_id}")
            
        except subprocess.CalledProcessError as e:
            print(f"Failed to submit {combo['job_name']}: {e}")
        except FileNotFoundError:
            print(f"sbatch command not found. Please submit manually: {script_path}")
            break
    
    # Clean up batch files after submission (only if not dry run and jobs were submitted)
    if not dry_run and submitted_jobs:
        print(f"\n🧹 Cleaning up {len(script_paths_to_cleanup)} batch files...")
        for script_path in script_paths_to_cleanup:
            try:
                script_path.unlink()  # Delete the file
            except FileNotFoundError:
                pass  # File already deleted, ignore
        print(f"Cleaned up batch files to avoid directory clutter")
    
    return submitted_jobs

def main():
    parser = argparse.ArgumentParser(description="Comprehensive ISO Agent Training")
    
    parser.add_argument("--algorithms", nargs='+', default=DEFAULT_ALGORITHMS,
                        help="Algorithms to train")
    parser.add_argument("--total-steps", type=int, default=100000,
                        help="Training steps per algorithm (default: 100000 for reasonable batch training)")
    parser.add_argument("--include-pretrained", action="store_true", default=True,
                        help="Include pretrained PCS models")
    parser.add_argument("--slurm", action="store_true",
                        help="Generate and submit SLURM jobs")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Show what would be done without doing it")
    parser.add_argument("--local", action="store_true",
                        help="Run training locally (not recommended)")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Force retraining even if models exist")
    
    args = parser.parse_args()
    
    print("Comprehensive ISO Agent Training System")
    print("=" * 80)
    
    # Generate training combinations
    print("Generating training combinations...")
    combinations = generate_training_combinations(args.algorithms, args.include_pretrained)
    
    print(f"   Total combinations: {len(combinations)}")
    print(f"   Algorithms: {', '.join(args.algorithms)}")
    print(f"   PCS policies: {len(PCS_POLICIES)} + {len(discover_pretrained_pcs_models())} pretrained")
    
    # Check existing models - only retrain if explicitly requested
    if not args.force_retrain:
        print(f"\nChecking for existing models...")
        results = check_existing_models(combinations)
        
        print(f"   Existing models: {len(results['existing'])}")
        print(f"   Models to train: {len(results['to_train'])}")
        
        if results['existing']:
            print(f"\nExisting models found:")
            for combo in results['existing'][:5]:  # Show first 5
                print(f"   {combo['job_name']}: {Path(combo['existing_model']).name}")
            if len(results['existing']) > 5:
                print(f"   ... and {len(results['existing']) - 5} more")
        
        combinations_to_train = results['to_train']
    else:
        combinations_to_train = combinations
        print(f"\n🔄 Force retrain enabled - will train all {len(combinations)} combinations")
    
    if not combinations_to_train:
        print(f"\nAll models already exist! Use --force-retrain to retrain.")
        return
    
    print(f"\nTraining plan: {len(combinations_to_train)} combinations")
    
    # Show training plan
    by_algorithm = {}
    for combo in combinations_to_train:
        algo = combo['algorithm']
        if algo not in by_algorithm:
            by_algorithm[algo] = []
        by_algorithm[algo].append(combo['pcs_policy_key'])
    
    for algo, policies in by_algorithm.items():
        print(f"   {algo}: {len(policies)} PCS policies ({', '.join(policies[:3])}{'...' if len(policies) > 3 else ''})")
    
    if args.dry_run:
        print(f"\nDRY RUN - Showing what would be trained:")
        for combo in combinations_to_train:
            print(f"   {combo['job_name']}: {combo['pcs_description']}")
        return
    
    if args.slurm:
        print(f"\nSLURM MODE - Submitting batch jobs...")
        submitted = submit_slurm_jobs(combinations_to_train, dry_run=False)
        
        if submitted:
            print(f"\nSuccessfully submitted {len(submitted)} jobs:")
            for job in submitted:
                print(f"   Job {job['job_id']}: {job['job_name']}")

            print(f"\nMonitor jobs with:")
            print(f"   squeue -u $USER")
            print(f"   sacct -j {','.join([job['job_id'] for job in submitted])}")
        
    elif args.local:
        print(f"\nLOCAL MODE - This will take a very long time!")
        print(f"   Estimated time: {len(combinations_to_train) * 6} hours")
        
        response = input("Continue with local training? (y/N): ")
        if response.lower() != 'y':
            print("Cancelled.")
            return
        
        # Run training locally (sequential)
        for combo in combinations_to_train:
            print(f"\n{'='*60}")
            print(f"Training: {combo['job_name']}")
            print(f"Description: {combo['pcs_description']}")
            print(f"{'='*60}")
            
            # Build command
            cmd = [
                'python', 'source/unified_train.py',
                '--omnisafe-algos', combo['algorithm'],
                '--total-steps', str(args.total_steps),
                '--pcs-policy-type', combo['pcs_policy_type']
            ]
            cmd.extend(combo['pcs_args'])
            
            try:
                subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
                print(f"Completed: {combo['job_name']}")
            except subprocess.CalledProcessError as e:
                print(f"Failed: {combo['job_name']} - {e}")
                
    else:
        print(f"\n💡 Use --slurm to submit batch jobs or --local for local training")
        print(f"   Recommended: --slurm (much faster with parallel execution)")

if __name__ == "__main__":
    main() 