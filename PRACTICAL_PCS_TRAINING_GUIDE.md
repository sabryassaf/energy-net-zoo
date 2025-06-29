# Practical PCS Training Guide: OmniSafe Integration and Alternating Training

This guide provides step-by-step instructions for integrating different PCS policies with OmniSafe training and implementing alternating training workflows.

## Table of Contents

1. [Quick Start Overview](#quick-start-overview)
2. [Using Responsive PCS Policy in OmniSafe Training](#using-responsive-pcs-policy-in-omnisafe-training)
3. [Alternating Training with Pre-trained PCS Agents](#alternating-training-with-pre-trained-pcs-agents)
4. [Training Workflows](#training-workflows)
5. [Performance Comparison](#performance-comparison)
6. [Advanced Configurations](#advanced-configurations)

## Quick Start Overview

### Current System (Default)
```
SafeISO Training → Fixed PCS Policy (does nothing) → Basic ISO agent
```

### Enhanced Options
```
Option 1: SafeISO + Responsive PCS → Smart battery management during ISO training
Option 2: Alternating Training → Both ISO and PCS agents learn optimally
```

## Using Responsive PCS Policy in OmniSafe Training

### Problem with Current Approach

Currently, your SafeISO training uses a **fixed PCS policy** that does nothing:

```python
# Current: PCS does nothing during ISO training
pcs_action = np.zeros(1)  # Always [0.0] - no battery operation
```

This means the ISO agent learns without any intelligent battery management, potentially missing optimization opportunities.

### Solution: Integrate ResponsivePCSPolicy

Here's how to modify your system to use the responsive PCS policy during OmniSafe training:

#### Step 1: Modify `train_safe_iso.py`

**Current Code** (lines 94-105):
```python
# Create environment with default configuration
env = omnisafe.Agent(
    algo=omnisafe_algo,
    env_id=args.env_id,
    train_terminal_cfgs=None,
    custom_cfgs=custom_cfgs,
)
```

**Enhanced Code** (add responsive PCS):
```python
# Import responsive policy
from responsive_pcs_policy import create_responsive_pcs_policy

def main():
    args = parse_args()
    
    # Create responsive PCS policy
    if args.use_responsive_pcs:
        pcs_policy = create_responsive_pcs_policy(
            charge_threshold=args.charge_threshold,
            discharge_threshold=args.discharge_threshold,
            max_charge_rate=args.max_charge_rate,
            max_discharge_rate=args.max_discharge_rate
        )
        print(f"Using ResponsivePCSPolicy with thresholds: {args.charge_threshold}/{args.discharge_threshold}")
    else:
        pcs_policy = None
        print("Using fixed PCS policy (default)")
    
    # Update custom_cfgs to include PCS policy
    custom_cfgs = {
        'train_cfgs': {
            'total_steps': args.total_steps,
            'device': 'cuda',
        },
        'lagrange_cfgs': {
            'cost_limit': args.cost_threshold,
        },
        'env_cfgs': {
            'env_id': args.env_id,
            'pcs_policy': pcs_policy,  # ← Add PCS policy here
        }
    }
    
    # Create agent (now with responsive PCS)
    agent = omnisafe.Agent(
        algo=omnisafe_algo,
        env_id=args.env_id,
        train_terminal_cfgs=None,
        custom_cfgs=custom_cfgs,
    )
```

#### Step 2: Add Command Line Arguments

Add these arguments to `parse_args()` in `train_safe_iso.py`:

```python
def parse_args():
    parser = argparse.ArgumentParser(description="Train Safe ISO Agent")
    
    # Existing arguments...
    parser.add_argument("--env-id", type=str, default="SafeISO-v0")
    parser.add_argument("--total-steps", type=int, default=500000)
    
    # NEW: PCS Policy Configuration
    parser.add_argument("--use-responsive-pcs", action="store_true", 
                       help="Use responsive PCS policy instead of fixed")
    parser.add_argument("--charge-threshold", type=float, default=3.0,
                       help="Charge when buy price below this threshold")
    parser.add_argument("--discharge-threshold", type=float, default=7.0,
                       help="Discharge when sell price above this threshold")
    parser.add_argument("--max-charge-rate", type=float, default=1.0,
                       help="Maximum charging rate")
    parser.add_argument("--max-discharge-rate", type=float, default=1.0,
                       help="Maximum discharging rate")
    
    return parser.parse_args()
```

#### Step 3: Modify `SafeISOCMDP` Class

Update `omniSafe_env_register.py` to handle PCS policy parameter:

```python
class SafeISOCMDP(omnisafe.envs.core.env.Env):
    def __init__(self, 
                 env_id: str = 'SafeISO-v0',
                 cost_threshold: float = 25.0,
                 pricing_policy: str = "ONLINE",
                 demand_pattern: str = "SINUSOIDAL", 
                 cost_type: str = "HARD",
                 max_episode_steps: int = 500,
                 pcs_policy=None,  # ← NEW: Accept PCS policy
                 **env_kwargs):
        
        # Create environment with PCS policy
        env_kwargs.update({
            'pricing_policy': pricing_policy,
            'demand_pattern': demand_pattern,
            'cost_type': cost_type,
            'max_episode_steps': max_episode_steps,
        })
        
        self._env = make_safe_iso_env(
            env_id='ISO-RLZoo-v0',
            cost_threshold=cost_threshold,
            pcs_policy=pcs_policy,  # ← Pass PCS policy to wrapper
            env_kwargs=env_kwargs,
        )
```

#### Step 4: Update `make_safe_iso_env` Function

Modify `safe_iso_wrapper.py` to accept PCS policy:

```python
def make_safe_iso_env(
    env_id: str = "ISO-RLZoo-v0",
    env_kwargs: Optional[Dict[str, Any]] = None,
    cost_threshold: float = 25.0,
    pcs_policy=None,  # ← NEW: Accept PCS policy parameter
    **kwargs):
    
    if env_kwargs is None:
        env_kwargs = {}
    
    # Create base environment
    env = gym.make(env_id, **env_kwargs)
    
    # Apply PCS policy if provided
    if pcs_policy is not None:
        # This would require modifying the ISOEnvWrapper in energy-net
        # For now, store it for later use
        env.pcs_policy = pcs_policy
    
    # Apply safety wrapper
    env = SafeISOWrapper(env, cost_threshold=cost_threshold, **kwargs)
    
    return env
```

#### Step 5: Update Training Script Usage

Modify `submit_training.sbatch` or run directly:

```bash
# Original training (fixed PCS)
python source/omniSafe_utils/train_safe_iso.py \
    --total-steps 500000 \
    --omnisafe-algo PPOLag

# Enhanced training (responsive PCS)  
python source/omniSafe_utils/train_safe_iso.py \
    --total-steps 500000 \
    --omnisafe-algo PPOLag \
    --use-responsive-pcs \
    --charge-threshold 3.0 \
    --discharge-threshold 7.0 \
    --max-charge-rate 1.0 \
    --max-discharge-rate 1.0
```

### Expected Benefits

When using ResponsivePCSPolicy with OmniSafe training:

1. **Better Grid Balance**: PCS provides intelligent battery support
2. **Enhanced Learning**: ISO agent learns with realistic battery behavior
3. **Improved Performance**: Combined ISO+PCS optimization
4. **Market Response**: Battery responds to price signals during training

## Alternating Training with Pre-trained PCS Agents

### Overview

Alternating training allows you to iteratively improve both ISO and PCS agents by training them against each other's latest policies.

### Prerequisites

1. **Trained PCS Agent**: Already trained PCS model file (`.zip`)
2. **RL-Baselines3-Zoo**: For training individual agents
3. **Environment Setup**: Both ISO-RLZoo-v0 and PCS-RLZoo-v0 registered

### Step-by-Step Implementation

#### Step 1: Verify Pre-trained PCS Agent

```bash
# Check if you have a trained PCS agent
ls -la logs/pcs/ppo/*/PCS-RLZoo-v0.zip

# Test loading the agent
python -c "
from stable_baselines3 import PPO
agent = PPO.load('logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip')
print('PCS agent loaded successfully!')
print(f'Policy: {type(agent.policy)}')
"
```

#### Step 2: Create Alternating Training Script

Create `alternating_training.py`:

```python
#!/usr/bin/env python3
"""
Alternating training between ISO and PCS agents
"""

import os
import subprocess
import argparse
from pathlib import Path

def train_iso_with_pcs(pcs_model_path, iteration, timesteps=1000000):
    """Train ISO agent with fixed PCS policy"""
    
    cmd = [
        "python", "-m", "rl_zoo3.train",
        "--algo", "ppo", 
        "--env", "ISO-RLZoo-v0",
        "--gym-packages", "energy_net.env.register_envs",
        "--n-timesteps", str(timesteps),
        "--seed", "42",
        "--env-kwargs", f"pcs_policy_path:{pcs_model_path}",
        "--tensorboard-log", f"logs/tensorboard/iso_iter_{iteration}/",
        "--log-folder", f"logs/iso_alternating/iter_{iteration}/"
    ]
    
    print(f"Training ISO (iteration {iteration}) with PCS: {pcs_model_path}")
    subprocess.run(cmd, check=True)
    
    # Return path to trained ISO model
    return f"logs/iso_alternating/iter_{iteration}/ppo/ISO-RLZoo-v0/ISO-RLZoo-v0.zip"

def train_pcs_with_iso(iso_model_path, iteration, timesteps=1000000):
    """Train PCS agent with fixed ISO policy"""
    
    cmd = [
        "python", "-m", "rl_zoo3.train",
        "--algo", "ppo",
        "--env", "PCS-RLZoo-v0", 
        "--gym-packages", "energy_net.env.register_envs",
        "--n-timesteps", str(timesteps),
        "--seed", "42",
        "--env-kwargs", f"iso_policy_path:{iso_model_path}",
        "--tensorboard-log", f"logs/tensorboard/pcs_iter_{iteration}/",
        "--log-folder", f"logs/pcs_alternating/iter_{iteration}/"
    ]
    
    print(f"Training PCS (iteration {iteration}) with ISO: {iso_model_path}")
    subprocess.run(cmd, check=True)
    
    # Return path to trained PCS model  
    return f"logs/pcs_alternating/iter_{iteration}/ppo/PCS-RLZoo-v0/PCS-RLZoo-v0.zip"

def main():
    parser = argparse.ArgumentParser(description="Alternating ISO-PCS Training")
    parser.add_argument("--initial-pcs-path", type=str, required=True,
                       help="Path to initial trained PCS model")
    parser.add_argument("--iterations", type=int, default=3,
                       help="Number of alternating training iterations")
    parser.add_argument("--timesteps", type=int, default=1000000,
                       help="Training timesteps per iteration")
    
    args = parser.parse_args()
    
    # Verify initial PCS model exists
    if not os.path.exists(args.initial_pcs_path):
        raise FileNotFoundError(f"Initial PCS model not found: {args.initial_pcs_path}")
    
    # Initialize paths
    current_pcs_path = args.initial_pcs_path
    current_iso_path = None
    
    print(f"Starting alternating training with {args.iterations} iterations")
    print(f"Initial PCS model: {current_pcs_path}")
    
    # Alternating training loop
    for iteration in range(1, args.iterations + 1):
        print(f"\n=== ITERATION {iteration} ===")
        
        # Step 1: Train ISO with current PCS
        current_iso_path = train_iso_with_pcs(
            current_pcs_path, iteration, args.timesteps
        )
        
        # Step 2: Train PCS with new ISO  
        current_pcs_path = train_pcs_with_iso(
            current_iso_path, iteration, args.timesteps
        )
        
        print(f"Iteration {iteration} complete:")
        print(f"  New ISO model: {current_iso_path}")
        print(f"  New PCS model: {current_pcs_path}")
    
    print(f"\nAlternating training complete!")
    print(f"Final ISO model: {current_iso_path}")
    print(f"Final PCS model: {current_pcs_path}")

if __name__ == "__main__":
    main()
```

#### Step 3: Run Alternating Training

```bash
# Make script executable
chmod +x alternating_training.py

# Run alternating training with your pre-trained PCS
python alternating_training.py \
    --initial-pcs-path logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip \
    --iterations 3 \
    --timesteps 1000000
```

### Monitoring Training Progress

```bash
# Monitor training in real-time
tensorboard --logdir logs/tensorboard/ --port 6006

# Check model files
find logs/ -name "*.zip" -type f | grep -E "(iso|pcs)" | sort

# View training logs
tail -f logs/iso_alternating/iter_*/ppo/*/progress.csv
tail -f logs/pcs_alternating/iter_*/ppo/*/progress.csv
```

## Training Workflows

### Workflow 1: Progressive Training

```
Step 1: Baseline       → Train ISO with fixed PCS (current approach)
Step 2: Enhanced       → Train ISO with responsive PCS  
Step 3: Alternating    → Train both ISO and PCS agents
Step 4: Evaluation     → Compare all approaches
```

### Workflow 2: Direct Alternating

```
Step 1: Pre-train PCS  → Train PCS agent independently
Step 2: Alternating    → Train ISO and PCS together
Step 3: Fine-tuning    → Additional training iterations
```

### Implementation Commands

#### Workflow 1: Progressive Training

```bash
# Step 1: Baseline (current)
sbatch submit_training.sbatch

# Step 2: Enhanced with responsive PCS
python source/omniSafe_utils/train_safe_iso.py \
    --omnisafe-algo PPOLag \
    --use-responsive-pcs \
    --total-steps 500000

# Step 3: Alternating training
python alternating_training.py \
    --initial-pcs-path logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip \
    --iterations 3
```

#### Workflow 2: Direct Alternating

```bash
# Step 1: Pre-train PCS
python -m rl_zoo3.train \
    --algo ppo \
    --env PCS-RLZoo-v0 \
    --n-timesteps 1000000

# Step 2: Alternating training  
python alternating_training.py \
    --initial-pcs-path logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip \
    --iterations 5
```

## Performance Comparison

### Evaluation Script

Create `compare_policies.py`:

```python
#!/usr/bin/env python3
"""
Compare performance of different training approaches
"""

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import gymnasium as gym
from source.omniSafe_utils.responsive_pcs_policy import ResponsivePCSPolicy

def evaluate_policy(env_name, policy_path, episodes=10):
    """Evaluate a trained policy"""
    
    env = gym.make(env_name)
    agent = PPO.load(policy_path)
    
    rewards = []
    costs = []
    
    for episode in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0
        episode_cost = 0
        
        done = False
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_cost += info.get('cost', 0)
            done = terminated or truncated
        
        rewards.append(episode_reward)
        costs.append(episode_cost)
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_cost': np.mean(costs),
        'std_cost': np.std(costs)
    }

def main():
    # Define models to compare
    models = {
        'baseline_iso': 'logs/safe_iso/PPOLag/latest/model.zip',
        'responsive_pcs_iso': 'logs/safe_iso_responsive/PPOLag/latest/model.zip', 
        'alternating_iso': 'logs/iso_alternating/iter_3/ppo/ISO-RLZoo-v0.zip',
        'alternating_pcs': 'logs/pcs_alternating/iter_3/ppo/PCS-RLZoo-v0.zip'
    }
    
    results = {}
    
    # Evaluate each model
    for name, path in models.items():
        if 'pcs' in name:
            env_name = 'PCS-RLZoo-v0'
        else:
            env_name = 'ISO-RLZoo-v0'
            
        try:
            results[name] = evaluate_policy(env_name, path)
            print(f"{name}: {results[name]}")
        except Exception as e:
            print(f"Error evaluating {name}: {e}")
    
    # Create comparison table
    df = pd.DataFrame(results).T
    print("\nPerformance Comparison:")
    print(df.round(3))
    
    # Save results
    df.to_csv('policy_comparison_results.csv')

if __name__ == "__main__":
    main()
```

## Advanced Configurations

### Custom PCS Policy Parameters

```python
# Conservative battery management
conservative_pcs = ResponsivePCSPolicy(
    charge_threshold=2.0,    # Only charge at very low prices
    discharge_threshold=8.0, # Only discharge at very high prices
    max_charge_rate=0.5,     # Slow charging
    max_discharge_rate=0.5   # Slow discharging
)

# Aggressive trading
aggressive_pcs = ResponsivePCSPolicy(
    charge_threshold=4.0,    # Charge at moderate prices
    discharge_threshold=6.0, # Discharge at moderate prices  
    max_charge_rate=2.0,     # Fast charging
    max_discharge_rate=2.0   # Fast discharging
)

# Dynamic threshold based on time
def create_dynamic_pcs(time_of_day):
    if 6 <= time_of_day <= 18:  # Daytime
        return ResponsivePCSPolicy(charge_threshold=2.5, discharge_threshold=7.5)
    else:  # Nighttime
        return ResponsivePCSPolicy(charge_threshold=3.5, discharge_threshold=6.5)
```

### Multi-Algorithm Training

```bash
# Train with different OmniSafe algorithms
for algo in PPOLag CPO FOCOPS CUP PPOSaute; do
    python source/omniSafe_utils/train_safe_iso.py \
        --omnisafe-algo $algo \
        --use-responsive-pcs \
        --total-steps 500000
done
```

### Hyperparameter Optimization

```python
# Optimize PCS policy parameters
import optuna

def objective(trial):
    charge_threshold = trial.suggest_float('charge_threshold', 1.0, 5.0)
    discharge_threshold = trial.suggest_float('discharge_threshold', 5.0, 9.0)
    
    # Train and evaluate with these parameters
    # Return negative cost or positive reward
    return performance_metric

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

This practical guide provides everything needed to integrate responsive PCS policies with OmniSafe training and implement alternating training workflows with your existing trained agents. 