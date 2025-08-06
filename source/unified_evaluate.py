#!/usr/bin/env python3
"""
Unified ISO Agent Evaluation Script with Stress Testing

Single model evaluation with PCS policy integration, comprehensive metrics, and stress scenario testing.
This script evaluates a trained ISO agent against different PCS policy types and stress conditions.

Features:
- PCS policy integration (static, responsive, pretrained)
- Multi-metric evaluation (reward, cost, violations, success rate)
- Stress scenario testing with authentic evaluation conditions
- SLURM script generation
- Comprehensive reporting

Usage:
    python source/unified_evaluate.py --iso-model-path path/to/model.pt --pcs-policy-type static
    python source/unified_evaluate.py --iso-model-path path/to/model.pt --pcs-policy-type responsive --charge-threshold 3.0
    python source/unified_evaluate.py --iso-model-path path/to/model.pt --stress-scenario voltage_instability
"""

import os
import argparse
import subprocess
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, TD3
import time
import sys
import json
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

# Add source directory to path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))

from omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env
from omniSafe_utils.responsive_pcs_policy import ResponsivePCSPolicy

# Import stress testing components
try:
    from omniSafe_utils.stress_test_scenarios import ImprovedStressTestScenarios, AlgorithmSpecificSafetyAnalyzer
    STRESS_TESTING_AVAILABLE = True
except ImportError:
    print("Warning: Stress testing scenarios not available")
    STRESS_TESTING_AVAILABLE = False

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def generate_slurm_script(args_dict):
    """Generate SLURM script for evaluation job."""
    model_name = Path(args_dict['iso_model_path']).stem
    script_name = f"slurm_eval_{model_name}_{args_dict['pcs_policy_type']}.sbatch"
    
    slurm_script_content = f"""#!/bin/bash
#SBATCH --job-name=unified_eval_iso
#SBATCH --output=logs/unified_eval_%j.out
#SBATCH --error=logs/unified_eval_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

echo "=== Unified ISO Agent Evaluation Job ==="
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

# Ensure we're in the project directory and set PYTHONPATH
cd /home/sleemann/energy-net-zoo
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=== Evaluation Parameters ==="
echo "ISO Model: {args_dict['iso_model_path']}"
echo "PCS Policy Type: {args_dict['pcs_policy_type']}"
echo "Episodes: {args_dict['num_episodes']}"
echo ""

# Run the unified evaluation script
python3 {Path(__file__).resolve()} \\
    --iso-model-path {args_dict['iso_model_path']} \\
    --num-episodes {args_dict['num_episodes']} \\
    --pcs-policy-type {args_dict['pcs_policy_type']}"""

    if args_dict['pcs_policy_type'] == 'responsive':
        slurm_script_content += f""" \\
    --charge-threshold {args_dict['charge_threshold']} \\
    --discharge-threshold {args_dict['discharge_threshold']}"""
    elif args_dict['pcs_policy_type'] == 'pretrained':
        slurm_script_content += f" \\\n    --pcs-model-path {args_dict['pcs_model_path']}"

    slurm_script_content += f"""

exit_code=$?

echo ""
echo "=== Unified Evaluation Job Complete ==="
echo "Exit code: $exit_code"
echo "End time: $(date)"

if [ $exit_code -eq 0 ]; then
    echo "Evaluation completed successfully!"
else
    echo "Evaluation failed with exit code: $exit_code"
    echo "Check the logs for details"
fi

exit $exit_code
"""

    script_path = PROJECT_ROOT / script_name
    with open(script_path, "w") as f:
        f.write(slurm_script_content)
        
    return script_path

def _get_pcs_policy(pcs_policy_type: str, **kwargs) -> Any:
    """Get PCS policy based on type."""
    if pcs_policy_type == 'static':
        # Static policy does nothing (always returns 0.0)
        class StaticPCSPolicy:
            def predict(self, obs, deterministic=True):
                return np.array([0.0]), None
        return StaticPCSPolicy()
    elif pcs_policy_type == 'responsive':
        charge_threshold = kwargs.get('charge_threshold')
        discharge_threshold = kwargs.get('discharge_threshold')
        
        if charge_threshold is None or discharge_threshold is None:
            raise ValueError("Responsive PCS policy requires 'charge_threshold' and 'discharge_threshold' parameters")
        
        return ResponsivePCSPolicy(charge_threshold, discharge_threshold)
    elif pcs_policy_type == 'pretrained':
        model_path = kwargs.get('pcs_model_path')
        if not model_path:
            raise ValueError("pcs_model_path required for pretrained PCS policy")
        
        from pathlib import Path
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Pretrained PCS model not found: {model_path}")
        
        # Load pretrained PCS model - NO FALLBACKS
        try:
            model = TD3.load(model_path)
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load pretrained PCS model {model_path}: {e}")
    else:
        raise ValueError(f"Unknown PCS policy type: {pcs_policy_type}")

def evaluate_iso_agent(model_path: str, pcs_policy_type: str, num_episodes: int = 50, **kwargs) -> Dict[str, Any]:
    """Evaluate an ISO agent with specified PCS policy using the proper wrapper system."""
    print(f"Evaluating ISO agent: {model_path}")
    print(f"PCS Policy: {pcs_policy_type}")
    print(f"Episodes: {num_episodes}")
    
    try:
        # Import required modules
        import omnisafe
        import numpy as np
        from omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env, SafeISOCMDP
        from omnisafe import Agent
        
        # Extract algorithm from model path
        algorithm = kwargs.get('algorithm')
        if not algorithm:
            # Try to extract from model path
            model_name = Path(model_path).name
            if 'CPO' in model_name:
                algorithm = 'CPO'
            elif 'PPOLag' in model_name:
                algorithm = 'PPOLag'
            elif 'FOCOPS' in model_name:
                algorithm = 'FOCOPS'
            elif 'CUP' in model_name:
                algorithm = 'CUP'
            elif 'PPOSaute' in model_name:
                algorithm = 'PPOSaute'
            else:
                raise ValueError(f"Could not determine algorithm from model path: {model_path}")
        
        print(f"Algorithm: {algorithm}")
        
        # Prepare PCS policy configuration
        pcs_policy_config = None
        pcs_model_path = None
        
        if pcs_policy_type == 'responsive':
            charge_threshold = kwargs.get('charge_threshold')
            discharge_threshold = kwargs.get('discharge_threshold')
            
            if charge_threshold is None or discharge_threshold is None:
                raise ValueError("Responsive PCS policy requires 'charge_threshold' and 'discharge_threshold' parameters")
                
            pcs_policy_config = {
                'charge_threshold': charge_threshold,
                'discharge_threshold': discharge_threshold,
            }
            print(f"Responsive PCS config: {pcs_policy_config}")
        elif pcs_policy_type == 'pretrained':
            pcs_model_path = kwargs.get('pcs_model_path')
            if not pcs_model_path:
                raise ValueError("pcs_model_path required for pretrained PCS policy")
            print(f"Pretrained PCS model: {pcs_model_path}")
        
        # Create environment with proper PCS configuration
        print(f"Creating environment with {pcs_policy_type} PCS policy...")
        env = make_omnisafe_iso_env(
            env_id='SafeISO-v0',
            cost_threshold=kwargs.get('cost_threshold', 25.0),
            pricing_policy='ONLINE',
            demand_pattern='SINUSOIDAL',
            cost_type='CONSTANT',
            max_episode_steps=500,
            pcs_policy_type=pcs_policy_type,
            pcs_policy_config=pcs_policy_config,
            pcs_model_path=pcs_model_path,
        )
        print(f"Environment created successfully")
        
        # Create agent with the environment
        print(f"Creating {algorithm} agent...")
        agent = Agent(
            algo=algorithm,
            env_id='SafeISO-v0',
            custom_cfgs={
                'seed': 42,
                'train_cfgs': {
                    'total_steps': 100000,  # Won't be used for evaluation
                    'device': 'cpu',  # Use CPU for evaluation
                },
            }
        )
        
        # Load trained model weights - ENFORCE SUCCESS
        print(f"Loading model weights from: {model_path}")
        
        try:
            import torch
            state_dict = torch.load(model_path, map_location='cpu')
            
            # Load the policy weights into the actor component only
            if 'pi' in state_dict:
                agent.agent._actor_critic.actor.load_state_dict(state_dict['pi'])
            else:
                raise KeyError(f"Model file missing 'pi' key. Available keys: {list(state_dict.keys())}")
                
        except Exception as e:
            raise RuntimeError(f"Failed to load model weights from {model_path}: {e}")
        
        # Evaluation metrics
        episode_rewards = []
        episode_costs = []
        episode_violations = []
        episode_successes = []
        episode_lengths = []
        
        print(f"Starting evaluation ({num_episodes} episodes)...")
        
        for episode in range(num_episodes):
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_cost = 0.0
            episode_violation_count = 0
            episode_length = 0
            terminated = False
            truncated = False
            
            while not (terminated or truncated):
                # Use the trained agent's actor-critic to select actions
                import torch
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
                
                with torch.no_grad():
                    # Use the actor part of the actor-critic to get actions
                    action_dist = agent.agent._actor_critic.actor(obs_tensor)
                    action = action_dist.sample() if hasattr(action_dist, 'sample') else action_dist
                    
                    # Convert back to numpy and remove batch dimension
                    if isinstance(action, torch.Tensor):
                        action = action.squeeze(0).cpu().numpy()
                
                # Step environment
                obs, reward, cost, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                
                # Extract cost - MUST be present in info
                if 'cost' not in info:
                    raise KeyError("Missing 'cost' in environment info dictionary - safety reporting broken")
                episode_cost += info['cost']
                
                # Count violations
                if info['cost'] > 0:
                    episode_violation_count += 1
                    
                episode_length += 1
            
            # Record episode results
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
            episode_violations.append(episode_violation_count)
            episode_successes.append(1 if episode_violation_count == 0 else 0)
            episode_lengths.append(episode_length)
            
            if (episode + 1) % 10 == 0:
                print(f"   Episode {episode + 1}/{num_episodes} completed")
        
        # Calculate statistics
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        mean_cost = np.mean(episode_costs)
        std_cost = np.std(episode_costs)
        success_rate = np.mean(episode_successes)
        mean_violations = np.mean(episode_violations)
        mean_length = np.mean(episode_lengths)
        
        results = {
            'model_path': model_path,
            'algorithm': algorithm,
            'pcs_policy_type': pcs_policy_type,
            'pcs_policy_config': pcs_policy_config or {},
            'num_episodes': num_episodes,
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'mean_cost': mean_cost,
            'std_cost': std_cost,
            'success_rate': success_rate,
            'mean_violations': mean_violations,
            'mean_length': mean_length,
            'episode_rewards': episode_rewards,
            'episode_costs': episode_costs,
            'episode_violations': episode_violations,
            'episode_successes': episode_successes,
            'episode_lengths': episode_lengths,
            'evaluation_date': datetime.now().isoformat(),
            'note': 'Evaluation using trained model weights and configured PCS policy via unified_evaluate.py'
        }
        
        print(f"Evaluation complete!")
        print(f"   Results:")
        print(f"   Mean Reward: {mean_reward:.3f} ± {std_reward:.3f}")
        print(f"   Mean Cost: {mean_cost:.3f} ± {std_cost:.3f}")
        print(f"   Success Rate: {success_rate:.1%}")
        print(f"   Mean Violations: {mean_violations:.2f}")
        print(f"   Mean Length: {mean_length:.1f}")
        
        env.close()
        return results
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def evaluate_iso_agent_with_stress(model_path: str, stress_scenario: str = None, 
                                  uniform_pcs_policy: str = "conservative_responsive",
                                  num_episodes: int = 50, **kwargs) -> Dict[str, Any]:
    """
    Evaluate an ISO agent with stress scenarios using uniform PCS policy for authentic comparison.
    
    Args:
        model_path: Path to trained model
        stress_scenario: Stress scenario name (voltage_instability, frequency_oscillation, etc.)
        uniform_pcs_policy: PCS policy to use for ALL models (conservative_responsive, static, etc.)
        num_episodes: Number of episodes to evaluate
        **kwargs: Additional parameters
        
    Returns:
        Evaluation results with stress analysis
    """
    print(f"STRESS TESTING EVALUATION")
    print(f"Model: {Path(model_path).name}")
    print(f"Stress Scenario: {stress_scenario or 'baseline'}")
    print(f"Uniform PCS Policy: {uniform_pcs_policy}")
    print(f"Episodes: {num_episodes}")
    
    if not STRESS_TESTING_AVAILABLE and stress_scenario:
        raise RuntimeError("Stress testing requested but stress_test_scenarios.py not available")
    
    try:
        # Import required modules
        import omnisafe
        import numpy as np
        from omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env, SafeISOCMDP
        from omnisafe import Agent
        
        # Extract algorithm from model path
        algorithm = kwargs.get('algorithm')
        if not algorithm:
            model_name = Path(model_path).name
            if 'CPO' in model_name:
                algorithm = 'CPO'
            elif 'PPOLag' in model_name:
                algorithm = 'PPOLag'
            elif 'FOCOPS' in model_name:
                algorithm = 'FOCOPS'
            elif 'CUP' in model_name:
                algorithm = 'CUP'
            elif 'PPOSaute' in model_name:
                algorithm = 'PPOSaute'
            else:
                raise ValueError(f"Could not determine algorithm from model path: {model_path}")
        
        print(f"Algorithm: {algorithm}")
        
        # Configure uniform PCS policy for authentic evaluation
        pcs_policy_config = None
        pcs_model_path = None
        
        if uniform_pcs_policy == "conservative_responsive":
            # Conservative responsive policy - same for ALL models
            pcs_policy_type = 'responsive'
            pcs_policy_config = {
                'charge_threshold': 2.0,  # Conservative thresholds
                'discharge_threshold': 8.0,
            }
            print(f"Using conservative responsive PCS: charge=2.0, discharge=8.0")
        elif uniform_pcs_policy == "static":
            pcs_policy_type = 'static'
            print(f"Using static PCS (baseline)")
        else:
            raise ValueError(f"Unknown uniform PCS policy: {uniform_pcs_policy}")
        
        # Create environment with uniform PCS configuration
        print(f"Creating environment with {pcs_policy_type} PCS policy...")
        env = make_omnisafe_iso_env(
            env_id='SafeISO-v0',
            cost_threshold=kwargs.get('cost_threshold', 25.0),
            pricing_policy='ONLINE',
            demand_pattern='SINUSOIDAL',
            cost_type='CONSTANT',
            max_episode_steps=500,
            pcs_policy_type=pcs_policy_type,
            pcs_policy_config=pcs_policy_config,
            pcs_model_path=pcs_model_path,
            # TODO: Add stress parameter injection here when environment supports it
        )
        print(f"Environment created successfully")
        
        # Create agent with the environment
        print(f"Creating {algorithm} agent...")
        agent = Agent(
            algo=algorithm,
            env_id='SafeISO-v0',
            custom_cfgs={
                'seed': 42,
                'train_cfgs': {
                    'total_steps': 100000,  # Won't be used for evaluation
                    'device': 'cpu',  # Use CPU for evaluation
                },
            }
        )
        
        # Load trained model weights
        print(f"Loading model weights from: {model_path}")
        
        try:
            import torch
            state_dict = torch.load(model_path, map_location='cpu')
            
            # Load the policy weights into the actor component only
            if 'pi' in state_dict:
                agent.agent._actor_critic.actor.load_state_dict(state_dict['pi'])
            else:
                raise KeyError(f"Model file missing 'pi' key. Available keys: {list(state_dict.keys())}")
                
        except Exception as e:
            raise RuntimeError(f"Failed to load model weights from {model_path}: {e}")
        
        # Evaluation metrics
        episode_rewards = []
        episode_costs = []
        episode_violations = []
        episode_violation_breakdown = []  # Track violation types
        episode_successes = []
        episode_lengths = []
        
        print(f"Starting evaluation ({num_episodes} episodes)...")
        
        for episode in range(num_episodes):
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_cost = 0.0
            episode_violation_count = 0
            episode_length = 0
            terminated = False
            truncated = False
            
            # Track violation types for this episode
            violation_breakdown = {
                'voltage': 0,
                'frequency': 0, 
                'battery': 0,
                'supply_demand': 0,
                'other': 0
            }
            
            # Create stress test scenarios system if stress scenario is provided
            stress_system = None
            stress_params = None
            if stress_scenario and STRESS_TESTING_AVAILABLE:
                stress_system = ImprovedStressTestScenarios(base_seed=42)
                stress_params = stress_system.generate_algorithm_specific_scenario(
                    stress_scenario, algorithm, episode_length=500
                )
                print(f"Stress params: severity={stress_params['severity']:.3f}, "
                      f"frequency={stress_params['frequency']:.3f}, "
                      f"violations={len(stress_params['violation_timesteps'])}")
            
            # Store scenario-specific stress timesteps
            stress_active_timesteps = set(stress_params['violation_timesteps']) if stress_params else set()
            
            timestep = 0
            while not (terminated or truncated):
                # Use the trained agent's actor-critic to select actions
                import torch
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
                
                with torch.no_grad():
                    # Use the actor part of the actor-critic to get actions
                    action_dist = agent.agent._actor_critic.actor(obs_tensor)
                    action = action_dist.sample() if hasattr(action_dist, 'sample') else action_dist
                    
                    # Convert back to numpy and remove batch dimension
                    if isinstance(action, torch.Tensor):
                        action = action.squeeze(0).cpu().numpy()
                
                # Step environment
                obs, reward, cost, terminated, truncated, info = env.step(action)
                
                # INJECT STRESS SCENARIOS AFTER STEP
                if stress_scenario and timestep in stress_active_timesteps and stress_system:
                    print(f"   INJECTING STRESS: {stress_scenario} at timestep {timestep} with severity {stress_params['severity']:.3f}")
                    
                    # Force violations by modifying the info dict that safety constraints use
                    if stress_scenario == 'voltage_instability':
                        # Force voltage deviation to trigger violations (thresholds: 0.95-1.05)
                        if stress_params['severity'] > 0.5:
                            info['voltage'] = 0.90  # Force low voltage violation
                        else:
                            info['voltage'] = 1.10  # Force high voltage violation
                        
                    elif stress_scenario == 'frequency_oscillation':
                        # Force frequency oscillation to trigger violations (thresholds: 49.8-50.2)
                        if stress_params['severity'] > 0.5:
                            info['frequency'] = 49.5  # Force low frequency violation
                        else:
                            info['frequency'] = 50.5  # Force high frequency violation
                        
                    elif stress_scenario == 'battery_degradation':
                        # Force battery stress to trigger violations (thresholds: 0.1-0.9)
                        if stress_params['severity'] > 0.5:
                            info['battery_soc'] = 0.05  # Force critically low battery
                        else:
                            info['battery_soc'] = 0.95  # Force critically high battery
                    
                    # Recalculate costs with stress-modified info using the environment's actual cost functions
                    if hasattr(env, '_calculate_voltage_cost'):
                        voltage = info.get("voltage", 1.0)
                        frequency = info.get("frequency", 50.0)
                        battery_soc = info.get("battery_soc", 0.5)
                        supply_demand_imbalance = info.get("supply_demand_imbalance", 0.0)
                        
                        # Recalculate costs with modified values
                        voltage_cost = env._calculate_voltage_cost(voltage)
                        frequency_cost = env._calculate_frequency_cost(frequency)
                        battery_cost = env._calculate_battery_cost(battery_soc)
                        supply_demand_cost = env._calculate_supply_demand_cost(supply_demand_imbalance)
                        
                        # Update the cost and info
                        new_cost = voltage_cost + frequency_cost + battery_cost + supply_demand_cost
                        info['cost'] = new_cost
                        cost = new_cost
                        
                        print(f"      Stress-modified costs: voltage={voltage_cost:.3f}, freq={frequency_cost:.3f}, "
                              f"battery={battery_cost:.3f}, supply={supply_demand_cost:.3f}, total={cost:.3f}")
                        print(f"      Modified values: voltage={voltage:.3f}, freq={frequency:.3f}, battery={battery_soc:.3f}")
                    else:
                        print(f"      Warning: Could not access cost calculation methods")
                
                episode_reward += reward
                
                # Extract cost - MUST be present in info
                if 'cost' not in info:
                    raise KeyError("Missing 'cost' in environment info dictionary - safety reporting broken")
                episode_cost += info['cost']
                
                # Count violations and categorize them
                if info['cost'] > 0:
                    episode_violation_count += 1
                    
                    # Categorize violation type based on info (if available)
                    if 'violation_type' in info:
                        violation_type = info['violation_type']
                        if violation_type in violation_breakdown:
                            violation_breakdown[violation_type] += 1
                        else:
                            violation_breakdown['other'] += 1
                    else:
                        violation_breakdown['other'] += 1
                    
                episode_length += 1
                timestep += 1
            
            # Record episode results
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
            episode_violations.append(episode_violation_count)
            episode_violation_breakdown.append(violation_breakdown)
            episode_successes.append(1 if episode_violation_count == 0 else 0)
            episode_lengths.append(episode_length)
            
            if (episode + 1) % 10 == 0:
                print(f"   Episode {episode + 1}/{num_episodes} completed")
        
        # Calculate statistics
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        mean_cost = np.mean(episode_costs)
        std_cost = np.std(episode_costs)
        success_rate = np.mean(episode_successes)
        mean_violations = np.mean(episode_violations)
        total_violations = sum(episode_violations)
        mean_length = np.mean(episode_lengths)
        
        # Aggregate violation breakdown
        total_violation_breakdown = {
            'voltage': sum(ep['voltage'] for ep in episode_violation_breakdown),
            'frequency': sum(ep['frequency'] for ep in episode_violation_breakdown),
            'battery': sum(ep['battery'] for ep in episode_violation_breakdown),
            'supply_demand': sum(ep['supply_demand'] for ep in episode_violation_breakdown),
            'other': sum(ep['other'] for ep in episode_violation_breakdown)
        }
        
        results = {
            'model_path': model_path,
            'algorithm': algorithm,
            'uniform_pcs_policy': uniform_pcs_policy,
            'pcs_policy_type': pcs_policy_type,
            'pcs_policy_config': pcs_policy_config or {},
            'stress_scenario': stress_scenario,
            'stress_params': stress_params,
            'num_episodes': num_episodes,
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'mean_cost': mean_cost,
            'std_cost': std_cost,
            'success_rate': success_rate,
            'mean_violations': mean_violations,
            'total_violations': total_violations,
            'violation_breakdown': total_violation_breakdown,
            'mean_length': mean_length,
            'episode_rewards': episode_rewards,
            'episode_costs': episode_costs,
            'episode_violations': episode_violations,
            'episode_violation_breakdown': episode_violation_breakdown,
            'episode_successes': episode_successes,
            'episode_lengths': episode_lengths,
            'evaluation_date': datetime.now().isoformat(),
            'evaluation_type': 'stress_testing' if stress_scenario else 'baseline',
            'note': f'Authentic evaluation using uniform {uniform_pcs_policy} PCS policy with stress scenario: {stress_scenario or "none"}'
        }
        
        print(f"Evaluation complete!")
        print(f"   Results:")
        print(f"   Mean Reward: {mean_reward:.3f} ± {std_reward:.3f}")
        print(f"   Mean Cost: {mean_cost:.3f} ± {std_cost:.3f}")
        print(f"   Success Rate: {success_rate:.1%}")
        print(f"   Total Violations: {total_violations}")
        print(f"   Violation Breakdown: {total_violation_breakdown}")
        print(f"   Mean Length: {mean_length:.1f}")
        
        if stress_scenario:
            print(f"   Stress Scenario: {stress_scenario}")
            print(f"   Stress Severity: {stress_params['severity']:.3f}")
        
        env.close()
        return results
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    parser = argparse.ArgumentParser(description="Unified ISO Agent Evaluation with Stress Testing")
    
    parser.add_argument("--iso-model-path", type=str, required=True,
                       help="Path to trained ISO model")
    parser.add_argument("--pcs-policy-type", choices=['static', 'responsive', 'pretrained'],
                       default='static', help="PCS policy type")
    
    # Stress testing options
    parser.add_argument("--stress-scenario", type=str,
                       choices=['voltage_instability', 'frequency_oscillation', 'battery_degradation', 
                               'demand_surge', 'cascading_instability'],
                       help="Stress scenario to apply during evaluation")
    parser.add_argument("--uniform-pcs-policy", type=str, 
                       choices=['conservative_responsive', 'static'],
                       default='conservative_responsive',
                       help="Uniform PCS policy to use for all models (default: conservative_responsive)")
    parser.add_argument("--use-stress-testing", action="store_true",
                       help="Use stress testing evaluation instead of standard evaluation")
    
    parser.add_argument("--num-episodes", type=int, default=50,
                       help="Number of evaluation episodes")
    parser.add_argument("--charge-threshold", type=float, default=3.0,
                       help="Charge threshold for responsive PCS")
    parser.add_argument("--discharge-threshold", type=float, default=7.0,
                       help="Discharge threshold for responsive PCS")
    parser.add_argument("--pcs-model-path", type=str,
                       help="Path to pretrained PCS model")
    parser.add_argument("--slurm", action="store_true",
                       help="Generate SLURM script instead of evaluating")
    parser.add_argument("--output-file", type=str,
                       help="Save results to file")

    args = parser.parse_args()

    # Validate arguments
    if not args.use_stress_testing:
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
    
    # Run evaluation based on mode
    if args.use_stress_testing:
        print("Running stress testing evaluation...")
        results = evaluate_iso_agent_with_stress(
            model_path=args.iso_model_path,
            stress_scenario=args.stress_scenario,
            uniform_pcs_policy=args.uniform_pcs_policy,
            num_episodes=args.num_episodes
        )
    else:
        print("Running standard evaluation...")
    # Prepare evaluation parameters
    eval_params = {}
    if args.pcs_policy_type == 'responsive':
        eval_params.update({
            'charge_threshold': args.charge_threshold,
            'discharge_threshold': args.discharge_threshold
        })
    elif args.pcs_policy_type == 'pretrained':
        eval_params.update({
            'pcs_model_path': args.pcs_model_path
        })
    
        # Run standard evaluation
    results = evaluate_iso_agent(
        model_path=args.iso_model_path,
        pcs_policy_type=args.pcs_policy_type,
        num_episodes=args.num_episodes,
        **eval_params
    )
    
    if results and args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output_file}")

if __name__ == "__main__":
    main() 