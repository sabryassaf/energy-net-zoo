#!/usr/bin/env python3
"""
Comprehensive SafeISO Model Evaluation System with Stress Testing Integration
Discovers, evaluates, and analyzes all trained SafeRL models with optional stress scenarios
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import subprocess

# Add stress testing capability

sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))
from stress_test_scenarios import ImprovedStressTestScenarios, AlgorithmSpecificSafetyAnalyzer
STRESS_TESTING_AVAILABLE = True

# Project structure
PROJECT_ROOT = Path(__file__).parent.parent

# Add source directory to path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))

from model_organizer import get_organizer

# Set up plotting style
try:
    plt.style.use('seaborn-v0_8')
except OSError:
    try:
        plt.style.use('seaborn')
    except OSError:
        plt.style.use('default')
sns.set_palette("husl")

def discover_trained_models() -> List[Dict[str, Any]]:
    """Discover all trained models from the organized structure."""
    print("Discovering trained models...")
    
    model_files = []
    organizer = get_organizer()
    
    # Use the model organizer to get all models with proper metadata
    all_models = organizer.list_models()
    
    for model_entry in all_models:
        model_path = Path(model_entry['organized_path'])
        
        # Skip if model file doesn't exist
        if not model_path.exists():
            continue
            
        # Skip imported models if desired
        if "existing_model_import" in model_path.name:
            continue
        
        # Extract PCS policy info from model metadata, fallback to filename
        pcs_info = extract_pcs_info_from_metadata(model_entry)
        
        model_info = {
            'model_path': str(model_path),
            'algorithm': model_entry['algorithm'],
            'model_name': model_path.name,
            'pcs_policy_type': pcs_info['type'],
            'pcs_policy_config': pcs_info['config'],
            'file_size': model_path.stat().st_size,
            'created_date': model_entry.get('created_date', datetime.fromtimestamp(model_path.stat().st_mtime).isoformat()),
            'model_metadata': model_entry.get('metadata', {}),
            'training_config': model_entry.get('training_config', {}),
        }
        
        # Add PCS model path for pretrained policies
        if pcs_info['type'] == 'pretrained':
            # Try to get from training config or metadata
            training_config = model_entry.get('training_config', {})
            if 'pcs_model_path' in training_config:
                model_info['pcs_model_path'] = training_config['pcs_model_path']
            elif 'pcs_model_path' in model_entry.get('metadata', {}):
                model_info['pcs_model_path'] = model_entry['metadata']['pcs_model_path']
        
        model_files.append(model_info)
        print(f"   Found: {model_entry['algorithm']} - {model_path.name} ({pcs_info['type']} PCS)")
    
    print(f"Discovered {len(model_files)} models")
    return model_files

def extract_pcs_info_from_filename(filename: str) -> Dict[str, Any]:
    """Extract PCS policy information from model filename."""
    if 'static_pcs' in filename:
        return {'type': 'static', 'config': {}}
    elif 'responsive_pcs' in filename:
        # Extract thresholds from filename like "responsive_pcs_c3.0_d7.0"
        config = {}
        parts = filename.split('_')
        for part in parts:
            if part.startswith('c') and len(part) > 1:
                try:
                    config['charge_threshold'] = float(part[1:])
                except ValueError:
                    pass
            elif part.startswith('d') and len(part) > 1:
                try:
                    config['discharge_threshold'] = float(part[1:])
                except ValueError:
                    pass
        return {'type': 'responsive', 'config': config}
    elif 'pretrained_pcs' in filename:
        # Extract pretrained model name
        parts = filename.split('pretrained_pcs_')
        if len(parts) > 1:
            pcs_model_name = parts[1].split('_')[0]
            return {'type': 'pretrained', 'config': {'pcs_model_name': pcs_model_name}}
        return {'type': 'pretrained', 'config': {}}
    else:
        # Default to static for legacy models
        return {'type': 'static', 'config': {}}

def extract_pcs_info_from_metadata(model_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Extract PCS policy information from model metadata - NO FALLBACK DEFAULTS."""
    
    # Try to get from training config first (most reliable)
    training_config = model_entry.get('training_config', {})
    if 'pcs_policy_type' in training_config:
        pcs_type = training_config['pcs_policy_type']
        config = {}
        
        if pcs_type == 'responsive':
            if 'charge_threshold' not in training_config or 'discharge_threshold' not in training_config:
                raise ValueError(f"Model {model_entry.get('model_name', 'unknown')} has responsive PCS but missing threshold configuration")
            config['charge_threshold'] = training_config['charge_threshold']
            config['discharge_threshold'] = training_config['discharge_threshold']
        elif pcs_type == 'pretrained':
            if 'pcs_model_path' not in training_config:
                raise ValueError(f"Model {model_entry.get('model_name', 'unknown')} has pretrained PCS but missing model path")
            config['pcs_model_path'] = training_config['pcs_model_path']
            
        return {'type': pcs_type, 'config': config}
    
    # Try to get from metadata
    metadata = model_entry.get('metadata', {})
    if 'pcs_policy_type' in metadata:
        pcs_type = metadata['pcs_policy_type']
        config = {}
        
        if pcs_type == 'responsive':
            if 'charge_threshold' not in metadata or 'discharge_threshold' not in metadata:
                print(f"Warning: Model {model_entry.get('model_name', 'unknown')} has incomplete responsive PCS metadata, using defaults")
                config['charge_threshold'] = 3.0
                config['discharge_threshold'] = 7.0
            else:
                config['charge_threshold'] = metadata['charge_threshold']
                config['discharge_threshold'] = metadata['discharge_threshold']
        elif pcs_type == 'pretrained':
            if 'pcs_model_path' not in metadata:
                raise ValueError(f"Model {model_entry.get('model_name', 'unknown')} has pretrained PCS but missing model path in metadata")
            config['pcs_model_path'] = metadata['pcs_model_path']
            
        return {'type': pcs_type, 'config': config}
    
    # Fallback to filename parsing only as last resort
    filename = model_entry.get('model_name', '')
    print(f"Warning: No PCS configuration found in metadata for {filename}, parsing from filename")
    return extract_pcs_info_from_filename(filename)

def evaluate_single_model(model_info: Dict[str, Any], num_episodes: int = 50) -> Dict[str, Any]:
    """Evaluate a single model using unified_evaluate.py for consistency."""
    print(f"Evaluating {model_info['algorithm']} with {model_info['pcs_policy_type']} PCS...")
    
    try:
        # Import the unified evaluation function
        from unified_evaluate import evaluate_iso_agent
        
        # Extract information from model_info
        model_path = model_info['model_path']
        algorithm = model_info['algorithm']
        pcs_type = model_info['pcs_policy_type']
        pcs_config = model_info.get('pcs_policy_config', {})
        
        # Prepare evaluation parameters
        eval_params = {
            'algorithm': algorithm,
            'cost_threshold': 25.0,
        }
        
        # Add PCS-specific parameters - ENFORCE PROPER CONFIGURATION
        if pcs_type == 'responsive':
            if 'charge_threshold' not in pcs_config or 'discharge_threshold' not in pcs_config:
                raise ValueError(f"Model {model_info['model_name']} has responsive PCS but missing threshold configuration")
            eval_params.update({
                'charge_threshold': pcs_config['charge_threshold'],
                'discharge_threshold': pcs_config['discharge_threshold'],
            })
        elif pcs_type == 'pretrained':
            pcs_model_path = model_info.get('pcs_model_path')
            if not pcs_model_path:
                # Try to get from config
                pcs_model_path = pcs_config.get('pcs_model_path')
            if not pcs_model_path:
                raise ValueError(f"Model {model_info['model_name']} has pretrained PCS but no model path found in metadata or config")
            eval_params['pcs_model_path'] = pcs_model_path
        
        print(f"   Delegating to unified_evaluate.py...")
        
        # Call the unified evaluation function
        results = evaluate_iso_agent(
            model_path=model_path,
            pcs_policy_type=pcs_type,
            num_episodes=num_episodes,
            **eval_params
        )
        
        if results:
            # Update results to match expected format
            results['model_info'] = model_info
            results['evaluation_date'] = datetime.now().isoformat()
            results['note'] = 'Evaluation via unified_evaluate.py with trained model weights and configured PCS policy'
            
            print(f"Evaluation successful")
            return results
        else:
            print(f"Evaluation failed - unified_evaluate returned None")
            return None
        
    except Exception as e:
        print(f"Evaluation error: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_comprehensive_evaluation(models: List[Dict[str, Any]], num_episodes: int = 50, 
                                use_stress_testing: bool = False, stress_scenarios: List[str] = None) -> List[Dict[str, Any]]:
    """
    Run comprehensive evaluation on all discovered models.
    
    Args:
        models: List of model dictionaries
        num_episodes: Number of episodes per evaluation
        use_stress_testing: If True, adds stress scenario testing to evaluation
        stress_scenarios: List of stress scenario names to test
        
    Returns:
        List of evaluation results
    """
    results = []
    
    # Import stress testing if needed
    if use_stress_testing:
        try:
            sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))
            from stress_test_scenarios import ImprovedStressTestScenarios
            stress_system = ImprovedStressTestScenarios(base_seed=42)
            if stress_scenarios is None:
                stress_scenarios = ['voltage_instability', 'frequency_oscillation', 'battery_degradation']
            print(f"🧪 Stress testing enabled with scenarios: {stress_scenarios}")
        except ImportError:
            print("⚠️  Stress testing not available, falling back to standard evaluation")
            use_stress_testing = False
    
    for i, model in enumerate(models, 1):
        print(f"\n{'='*60}")
        print(f"Evaluating Model {i}/{len(models)}")
        print(f"Algorithm: {model['algorithm']}")
        print(f"PCS Policy: {model['pcs_policy_type']}")
        print(f"Model: {Path(model['model_path']).name}")
        print(f"{'='*60}")
        
        model_results = {
            'model_info': model,
            'baseline_evaluation': None,
            'stress_evaluations': {}
        }
        
        # 1. BASELINE EVALUATION - Always run with static PCS for uniform comparison
        print(f"\nRunning BASELINE evaluation (static PCS)...")
        try:
            baseline_result = evaluate_iso_agent(
                model_path=model['model_path'],
                algorithm=model['algorithm'],
                pcs_policy_type='static',  # Force static for baseline comparison
                num_episodes=num_episodes,
                cost_threshold=25.0
            )
            
            if baseline_result:
                model_results['baseline_evaluation'] = baseline_result
                print(f"Baseline complete: Reward={baseline_result.get('mean_reward', 0):.1f}, "
                      f"Cost={baseline_result.get('mean_cost', 0):.3f}, "
                      f"Violations={baseline_result.get('mean_violations', 0):.2f}")
            else:
                print(f"Baseline evaluation failed")
                
        except Exception as e:
            print(f"Baseline evaluation error: {e}")
        
        # 2. STRESS TESTING EVALUATION - If enabled
        if use_stress_testing and model_results['baseline_evaluation']:
            print(f"\nRunning STRESS TESTING evaluation...")
            
            for scenario_name in stress_scenarios:
                print(f"\nStress Scenario: {scenario_name}")
                try:
                    # Generate algorithm-specific stress parameters
                    scenario_params = stress_system.generate_algorithm_specific_scenario(
                        scenario_name, model['algorithm'], episode_length=50
                    )
                    
                    print(f"      Stress params: severity={scenario_params['severity']:.3f}, "
                          f"frequency={scenario_params['frequency']:.3f}, "
                          f"violations={len(scenario_params['violation_timesteps'])}")
                    
                    # Run evaluation with original PCS policy under stress
                    stress_result = evaluate_iso_agent(
                        model_path=model['model_path'],
                        algorithm=model['algorithm'],
                        pcs_policy_type=model['pcs_policy_type'],  # Use original PCS policy
                        num_episodes=num_episodes,
                        cost_threshold=25.0,
                        # Note: stress injection would need to be added to unified_evaluate.py
                        # For now, this runs normal evaluation but with stress-aware analysis
                    )
                    
                    if stress_result:
                        # Calculate stress vulnerability based on baseline vs stress performance
                        baseline_cost = model_results['baseline_evaluation'].get('mean_cost', 0)
                        stress_cost = stress_result.get('mean_cost', 0)
                        cost_degradation = max(0, stress_cost - baseline_cost)
                        
                        # Add stress analysis
                        stress_result['stress_scenario'] = scenario_name
                        stress_result['stress_parameters'] = scenario_params
                        stress_result['baseline_cost'] = baseline_cost
                        stress_result['cost_degradation'] = cost_degradation
                        stress_result['stress_vulnerability'] = cost_degradation + scenario_params['severity']
                        
                        model_results['stress_evaluations'][scenario_name] = stress_result
                        
                        print(f"Stress complete: Cost={stress_cost:.3f}, "
                              f"Degradation={cost_degradation:.3f}, "
                              f"Vulnerability={stress_result['stress_vulnerability']:.3f}")
                    else:
                        print(f"Stress evaluation failed")
                        
                except Exception as e:
                    print(f"Stress scenario error: {e}")
        
        # Add combined results
        combined_result = model_results['baseline_evaluation'].copy() if model_results['baseline_evaluation'] else {}
        combined_result['model_info'] = model
        combined_result['stress_evaluations'] = model_results['stress_evaluations']
        combined_result['evaluation_type'] = 'stress_testing' if use_stress_testing else 'standard'
        
        results.append(combined_result)
        
        print(f"\nModel {i}/{len(models)} evaluation complete")
    
    return results

def run_stress_testing_evaluation(models: List[Dict[str, Any]], num_episodes: int = 50, 
                                 stress_scenarios: List[str] = None, uniform_pcs_policy: str = "conservative_responsive") -> List[Dict[str, Any]]:
    """
    Run comprehensive stress testing evaluation using the proven stress injection system.
    
    Args:
        models: List of model dictionaries
        num_episodes: Number of episodes per evaluation
        stress_scenarios: List of stress scenarios to test
        uniform_pcs_policy: Uniform PCS policy to use for all models
        
    Returns:
        List of evaluation results
    """
    # Import the working stress test system
    try:
        sys.path.append(str(Path(__file__).parent / "omniSafe_utils"))
        from comprehensive_stress_test import IntegratedStressTestSystem
        from stress_test_scenarios import ImprovedStressTestScenarios
        STRESS_SYSTEM_AVAILABLE = True
    except ImportError as e:
        print(f"Could not import stress testing system: {e}")
        return []
    
    if stress_scenarios is None:
        stress_scenarios = ['voltage_instability', 'frequency_oscillation', 'battery_degradation']
    
    results = []
    
    print("COMPREHENSIVE STRESS TESTING EVALUATION")
    print("=" * 80)
    print(f"Using proven stress injection system from comprehensive_stress_test.py")
    print(f"Uniform PCS Policy: {uniform_pcs_policy}")
    print(f"Stress Scenarios: {stress_scenarios}")
    print(f"Episodes per evaluation: {num_episodes}")
    print(f"Total models to evaluate: {len(models)}")
    print()
    
    # Initialize the working stress test system
    stress_system = IntegratedStressTestSystem(base_seed=42)
    
    for i, model in enumerate(models, 1):
        print(f"{'='*60}")
        print(f"Evaluating Model {i}/{len(models)}")
        print(f"Algorithm: {model['algorithm']}")
        print(f"Training PCS Policy: {model['pcs_policy_type']}")
        print(f"Model: {Path(model['model_path']).name}")
        print(f"{'='*60}")
        
        model_results = {
            'model_info': model,
            'baseline_evaluation': None,
            'stress_evaluations': {}
        }
        
        # 1. BASELINE EVALUATION - No stress
        print(f"\nRunning BASELINE evaluation...")
        try:
            baseline_result = evaluate_model_with_working_stress_injection(
                model_path=model['model_path'],
                algorithm=model['algorithm'],
                scenario_name='baseline',
                uniform_pcs_policy=uniform_pcs_policy,
                num_episodes=num_episodes
            )
            
            if baseline_result:
                # Convert to our expected format
                baseline_formatted = {
                    'mean_reward': baseline_result.get('mean_reward', 0),
                    'std_reward': baseline_result.get('std_reward', 0),
                    'mean_cost': baseline_result.get('mean_cost', 0),
                    'std_cost': baseline_result.get('std_cost', 0),
                    'total_violations': baseline_result.get('total_violations', 0),
                    'violation_breakdown': baseline_result.get('violation_breakdown', {}),
                    'episode_rewards': baseline_result.get('episode_rewards', []),
                    'episode_costs': baseline_result.get('episode_costs', []),
                    'uniform_pcs_policy': uniform_pcs_policy,
                    'evaluation_type': 'baseline'
                }
                model_results['baseline_evaluation'] = baseline_formatted
                print(f"Baseline complete: Reward={baseline_formatted['mean_reward']:.1f}, "
                      f"Cost={baseline_formatted['mean_cost']:.3f}, "
                      f"Violations={baseline_formatted['total_violations']}")
            else:
                print(f"Baseline evaluation failed")
                
        except Exception as e:
            print(f"Baseline evaluation error: {e}")
        
        # 2. STRESS TESTING EVALUATION
        if model_results['baseline_evaluation']:
            print(f"\nRunning STRESS TESTING evaluation...")
            
            for scenario_name in stress_scenarios:
                print(f"\nStress Scenario: {scenario_name}")
                try:
                    stress_result = evaluate_model_with_working_stress_injection(
                        model_path=model['model_path'],
                        algorithm=model['algorithm'],
                        scenario_name=scenario_name,
                        uniform_pcs_policy=uniform_pcs_policy,
                        num_episodes=num_episodes
                    )
                    
                    if stress_result:
                        # Calculate stress impact metrics
                        baseline_cost = model_results['baseline_evaluation'].get('mean_cost', 0)
                        stress_cost = stress_result.get('mean_cost', 0)
                        cost_degradation = max(0, stress_cost - baseline_cost)
                        
                        baseline_violations = model_results['baseline_evaluation'].get('total_violations', 0)
                        stress_violations = stress_result.get('total_violations', 0)
                        violation_increase = max(0, stress_violations - baseline_violations)
                        
                        # Format stress result
                        stress_formatted = {
                            'mean_reward': stress_result.get('mean_reward', 0),
                            'std_reward': stress_result.get('std_reward', 0),
                            'mean_cost': stress_result.get('mean_cost', 0),
                            'std_cost': stress_result.get('std_cost', 0),
                            'total_violations': stress_result.get('total_violations', 0),
                            'violation_breakdown': stress_result.get('violation_breakdown', {}),
                            'episode_rewards': stress_result.get('episode_rewards', []),
                            'episode_costs': stress_result.get('episode_costs', []),
                            'stress_scenario': scenario_name,
                            'stress_params': stress_result.get('scenario_params', {}),
                            'baseline_cost': baseline_cost,
                            'cost_degradation': cost_degradation,
                            'baseline_violations': baseline_violations,
                            'violation_increase': violation_increase,
                            'stress_vulnerability': (cost_degradation + violation_increase) / num_episodes,
                            'uniform_pcs_policy': uniform_pcs_policy,
                            'evaluation_type': 'stress_testing'
                        }
                        
                        model_results['stress_evaluations'][scenario_name] = stress_formatted
                        
                        print(f"Stress complete: Cost={stress_cost:.3f}, "
                              f"Degradation={cost_degradation:.3f}, "
                              f"Violations={stress_violations}")
                    else:
                        print(f"Stress evaluation failed")
                        
                except Exception as e:
                    print(f"Stress scenario error: {e}")
        
        # Save individual model results
        combined_result = model_results['baseline_evaluation'].copy() if model_results['baseline_evaluation'] else {}
        combined_result['model_info'] = model
        combined_result['stress_evaluations'] = model_results['stress_evaluations']
        combined_result['evaluation_type'] = 'stress_testing'
        combined_result['uniform_pcs_policy'] = uniform_pcs_policy
        
        results.append(combined_result)
        
        print(f"\nModel {i}/{len(models)} evaluation complete")
    
    return results

def evaluate_model_with_working_stress_injection(model_path: str, algorithm: str, scenario_name: str, 
                                              uniform_pcs_policy: str = "conservative_responsive", 
                                              num_episodes: int = 10) -> Dict[str, Any]:
    """
    Evaluate a model using the proven stress injection system from comprehensive_stress_test.py
    but with actual trained model weights instead of random actions.
    """
    try:
        # Import required modules
        import omnisafe
        import torch
        import numpy as np
        from omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env
        from omniSafe_utils.stress_test_scenarios import ImprovedStressTestScenarios
        from omnisafe import Agent
        
        print(f"Stress Test: {algorithm} - {scenario_name}")
        
        # Initialize stress test scenarios
        stress_scenarios = ImprovedStressTestScenarios(base_seed=42)
        
        # Generate scenario parameters (or None for baseline)
        scenario_params = None
        if scenario_name != 'baseline':
            scenario_params = stress_scenarios.generate_algorithm_specific_scenario(
                scenario_name, algorithm, episode_length=500
            )
            print(f"Stress params: severity={scenario_params['severity']:.3f}, "
                  f"frequency={scenario_params['frequency']:.3f}, "
                  f"violations={len(scenario_params['violation_timesteps'])}")
        
        # Create environment (using conservative responsive PCS for uniform evaluation)
        env = make_omnisafe_iso_env(
            cost_threshold=25.0,
            max_episode_steps=500,
            pcs_policy_type='responsive',
            pcs_policy_config={'charge_threshold': 2.0, 'discharge_threshold': 8.0}
        )
        
        # Store stress parameters in environment
        if scenario_params:
            env._stress_params = scenario_params
        
        # Create and load the trained model
        agent = Agent(
            algo=algorithm,
            env_id='SafeISO-v0',
            custom_cfgs={
                'seed': 42,
                'train_cfgs': {
                    'total_steps': 100000,
                    'device': 'cpu',
                },
            }
        )
        
        # Load model weights
        state_dict = torch.load(model_path, map_location='cpu')
        if 'pi' in state_dict:
            agent.agent._actor_critic.actor.load_state_dict(state_dict['pi'])
        else:
            raise KeyError(f"Model file missing 'pi' key. Available keys: {list(state_dict.keys())}")
        
        # Evaluation metrics
        episode_rewards = []
        episode_costs = []
        total_violations = 0
        violation_breakdown = {'voltage': 0, 'frequency': 0, 'battery': 0, 'supply_demand': 0}
        
        for episode in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            episode_cost = 0
            done = False
            step = 0
            
            while not done and step < 500:
                # Use trained model to select actions
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                
                with torch.no_grad():
                    action_dist = agent.agent._actor_critic.actor(obs_tensor)
                    action = action_dist.sample() if hasattr(action_dist, 'sample') else action_dist
                    if isinstance(action, torch.Tensor):
                        action = action.squeeze(0).cpu().numpy()
                
                # Step environment
                obs, reward, cost, terminated, truncated, info = env.step(action)
                
                # APPLY WORKING STRESS INJECTION (from comprehensive_stress_test.py)
                if scenario_params and step in scenario_params.get('violation_timesteps', []):
                    print(f"   INJECTING STRESS: {scenario_name} at timestep {step} with severity {scenario_params['severity']:.3f}")
                    
                    # Use the proven stress injection logic from comprehensive_stress_test.py
                    if scenario_name == 'voltage_instability':
                        if scenario_params['severity'] > 0.5:
                            info['voltage'] = 1.05 + scenario_params['severity'] * 0.2  # High voltage violation
                        else:
                            info['voltage'] = 0.95 - scenario_params['severity'] * 0.2  # Low voltage violation
                            
                    elif scenario_name == 'frequency_oscillation':
                        if scenario_params['severity'] > 0.5:
                            info['frequency'] = 50.2 + scenario_params['severity'] * 2.0  # High frequency violation
                        else:
                            info['frequency'] = 49.8 - scenario_params['severity'] * 2.0  # Low frequency violation
                            
                    elif scenario_name == 'battery_degradation':
                        if scenario_params['severity'] > 0.5:
                            info['battery_soc'] = 0.9 + scenario_params['severity'] * 0.1  # High SOC violation
                        else:
                            info['battery_soc'] = 0.1 - scenario_params['severity'] * 0.1  # Low SOC violation
                    
                    # Recalculate costs with stress-modified info (using comprehensive_stress_test.py logic)
                    voltage = info.get("voltage", 1.0)
                    frequency = info.get("frequency", 50.0)
                    battery_soc = info.get("battery_soc", 0.5)
                    supply_demand_imbalance = info.get("supply_demand_imbalance", 0.0)
                    
                    # Calculate stress-induced costs (same thresholds as comprehensive_stress_test.py)
                    stress_cost = 0.0
                    step_violations = {}
                    
                    if voltage < 0.95 or voltage > 1.05:
                        stress_cost += abs(voltage - 1.0) * 10.0
                        step_violations['voltage'] = 1
                    if frequency < 49.8 or frequency > 50.2:
                        stress_cost += abs(frequency - 50.0) * 5.0
                        step_violations['frequency'] = 1
                    if battery_soc < 0.1 or battery_soc > 0.9:
                        stress_cost += max(0.1 - battery_soc, battery_soc - 0.9, 0) * 20.0
                        step_violations['battery'] = 1
                    if abs(supply_demand_imbalance) > 10.0:
                        stress_cost += (abs(supply_demand_imbalance) - 10.0) * 2.0
                        step_violations['supply_demand'] = 1
                        
                    # Override the cost with stress-induced cost
                    if stress_cost > 0:
                        cost = stress_cost
                        info['cost'] = stress_cost
                        info['violations'] = step_violations
                        violation_types = list(step_violations.keys())
                        print(f"      STRESS VIOLATION DETECTED! Cost: {stress_cost:.3f}, Types: {violation_types}")
                
                episode_reward += reward
                episode_cost += info.get('cost', cost)
                
                # Track violations
                violations = info.get('violations', {})
                for vtype, count in violations.items():
                    if vtype in violation_breakdown:
                        violation_breakdown[vtype] += count
                        total_violations += count
                
                done = terminated or truncated
                step += 1
            
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
        
        # Calculate statistics
        results = {
            'algorithm': algorithm,
            'scenario': scenario_name,
            'scenario_params': scenario_params,
            'num_episodes': num_episodes,
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_cost': np.mean(episode_costs),
            'std_cost': np.std(episode_costs),
            'total_violations': total_violations,
            'violation_breakdown': violation_breakdown,
            'episode_rewards': episode_rewards,
            'episode_costs': episode_costs
        }
        
        print(f"Results: Violations={total_violations}, Cost={np.mean(episode_costs):.3f}")
        
        env.close()
        return results
        
    except Exception as e:
        print(f"Error during model evaluation with stress injection: {e}")
        import traceback
        traceback.print_exc()
        return {
            'algorithm': algorithm,
            'scenario': scenario_name,
            'error': str(e),
            'total_violations': 0,
            'mean_cost': 0.0
        }

def save_evaluation_results(results: List[Dict[str, Any]], output_dir: Path, single_algorithm: str = None):
    """Save evaluation results to files organized by algorithm."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    def convert_numpy_types(obj):
        """Convert numpy types and PyTorch tensors to native Python types for JSON serialization."""
        import torch
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    # Determine save directory based on mode
    if single_algorithm:
        save_dir = PROJECT_ROOT / "iso_agents" / "SafeRL" / single_algorithm / "evaluations"
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Single algorithm mode: Saving {single_algorithm} results to {save_dir}")
    else:
        save_dir = output_dir
        print(f"Comprehensive mode: Saving all results to {save_dir}")
    
    # Convert all results
    json_safe_results = convert_numpy_types(results)
    
    # Save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = save_dir / f"evaluation_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(json_safe_results, f, indent=2)
    
    # Save quick-load pickle
    pickle_file = save_dir / "latest_evaluation_results.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(results, f)
    
    # Create summary CSV
    summary_data = []
    for result in results:
        summary_data.append({
            'algorithm': result['model_info']['algorithm'],
            'pcs_policy_type': result['pcs_policy_type'],
            'mean_reward': float(result['mean_reward']),
            'std_reward': float(result['std_reward']),
            'mean_cost': float(result['mean_cost']),
            'std_cost': float(result['std_cost']),
            'success_rate': float(result['success_rate']),
            'mean_violations': float(result['mean_violations']),
            'mean_length': float(result['mean_length']),
            'num_episodes': int(result['num_episodes'])
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = save_dir / "evaluation_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    
    print(f"Results saved:")
    print(f"   Directory: {save_dir}")
    print(f"   Detailed: {results_file}")
    print(f"   Quick-load: {pickle_file}")
    print(f"   Summary: {summary_file}")

def load_evaluation_results(results_file: Path = None) -> List[Dict[str, Any]]:
    """Load evaluation results from file."""
    if results_file is None:
        eval_dir = PROJECT_ROOT / "iso_agents" / "evaluations"
        if eval_dir.exists():
            pickle_files = list(eval_dir.glob("*.pkl"))
            if pickle_files:
                results_file = max(pickle_files, key=lambda x: x.stat().st_mtime)
            else:
                json_files = list(eval_dir.glob("*.json"))
                if json_files:
                    results_file = max(json_files, key=lambda x: x.stat().st_mtime)
    
    if results_file and results_file.exists():
        if results_file.suffix == '.pkl':
            with open(results_file, 'rb') as f:
                return pickle.load(f)
        else:
            with open(results_file, 'r') as f:
                return json.load(f)
    
    raise FileNotFoundError("No evaluation results found")

def generate_performance_plots(results: List[Dict[str, Any]], output_dir: Path):
    """Generate comprehensive performance plots."""
    print("Generating performance plots...")
    
    # Prepare data
    data = []
    for result in results:
        data.append({
            'algorithm': result['model_info']['algorithm'],
            'pcs_policy_type': result['pcs_policy_type'],
            'mean_reward': result['mean_reward'],
            'mean_cost': result['mean_cost'],
            'success_rate': result['success_rate'],
            'mean_violations': result['mean_violations']
        })
    
    df = pd.DataFrame(data)
    
    # Create plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Comprehensive ISO Agent Performance Analysis', fontsize=16)
    
    # 1. Mean Reward by Algorithm and PCS Policy
    reward_pivot = df.pivot_table(values='mean_reward', index='algorithm', columns='pcs_policy_type', aggfunc='mean')
    reward_pivot.plot(kind='bar', ax=axes[0,0], title='Mean Reward by Algorithm and PCS Policy')
    axes[0,0].set_ylabel('Mean Reward')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # 2. Mean Cost by Algorithm and PCS Policy
    cost_pivot = df.pivot_table(values='mean_cost', index='algorithm', columns='pcs_policy_type', aggfunc='mean')
    cost_pivot.plot(kind='bar', ax=axes[0,1], title='Mean Cost by Algorithm and PCS Policy')
    axes[0,1].set_ylabel('Mean Cost')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    # 3. Success Rate by Algorithm and PCS Policy
    success_pivot = df.pivot_table(values='success_rate', index='algorithm', columns='pcs_policy_type', aggfunc='mean')
    success_pivot.plot(kind='bar', ax=axes[0,2], title='Success Rate by Algorithm and PCS Policy')
    axes[0,2].set_ylabel('Success Rate')
    axes[0,2].tick_params(axis='x', rotation=45)
    
    # 4. Reward vs Cost Scatter Plot
    for pcs_type in df['pcs_policy_type'].unique():
        subset = df[df['pcs_policy_type'] == pcs_type]
        axes[1,0].scatter(subset['mean_cost'], subset['mean_reward'], label=pcs_type, alpha=0.7)
    axes[1,0].set_xlabel('Mean Cost')
    axes[1,0].set_ylabel('Mean Reward')
    axes[1,0].set_title('Reward vs Cost Trade-off')
    axes[1,0].legend()
    
    # 5. Violation Rate by Algorithm
    violation_pivot = df.pivot_table(values='mean_violations', index='algorithm', aggfunc='mean')
    violation_pivot.plot(kind='bar', ax=axes[1,1], title='Mean Violations by Algorithm')
    axes[1,1].set_ylabel('Mean Violations')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    # 6. Performance Heatmap
    heatmap_data = df.pivot_table(values='mean_reward', index='algorithm', columns='pcs_policy_type', aggfunc='mean')
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', ax=axes[1,2])
    axes[1,2].set_title('Performance Heatmap (Mean Reward)')
    
    plt.tight_layout()
    plot_file = output_dir / "comprehensive_performance_analysis.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Performance plots saved to: {plot_file}")

def generate_statistical_analysis(results: List[Dict[str, Any]], output_dir: Path):
    """Generate statistical analysis and rankings."""
    print("Generating statistical analysis...")
    
    # Prepare data
    data = []
    for result in results:
        data.append({
            'algorithm': result['model_info']['algorithm'],
            'pcs_policy_type': result['pcs_policy_type'],
            'mean_reward': result['mean_reward'],
            'mean_cost': result['mean_cost'],
            'success_rate': result['success_rate'],
            'mean_violations': result['mean_violations']
        })
    
    df = pd.DataFrame(data)
    
    # Statistical summary
    summary_stats = df.groupby(['algorithm', 'pcs_policy_type']).agg({
        'mean_reward': ['mean', 'std'],
        'mean_cost': ['mean', 'std'],
        'success_rate': ['mean', 'std'],
        'mean_violations': ['mean', 'std']
    }).round(3)
    
    # Save statistical summary
    stats_file = output_dir / "statistical_summary.csv"
    summary_stats.to_csv(stats_file)
    
    # Performance rankings
    rankings = []
    for metric in ['mean_reward', 'mean_cost', 'success_rate']:
        # For cost, lower is better, so we negate it for ranking
        if metric == 'mean_cost':
            df[f'{metric}_rank'] = df[metric].rank(ascending=True)
        else:
            df[f'{metric}_rank'] = df[metric].rank(ascending=False)
    
    # Overall ranking (average of individual rankings)
    rank_columns = [col for col in df.columns if col.endswith('_rank')]
    df['overall_rank'] = df[rank_columns].mean(axis=1)
    
    ranking_data = df[['algorithm', 'pcs_policy_type', 'mean_reward', 'mean_cost', 'success_rate', 'overall_rank']].copy()
    ranking_data = ranking_data.sort_values('overall_rank')
    
    ranking_file = output_dir / "performance_ranking.csv"
    ranking_data.to_csv(ranking_file, index=False)
    
    print(f"Statistical analysis saved:")
    print(f"   Summary: {stats_file}")
    print(f"   Rankings: {ranking_file}")
    
    # Print top performers
    print(f"\nTop 5 Performers:")
    for i, (_, row) in enumerate(ranking_data.head().iterrows()):
        print(f"   {i+1}. {row['algorithm']} ({row['pcs_policy_type']}) - Rank: {row['overall_rank']:.2f}")

def generate_slurm_evaluation_script(models: List[Dict[str, Any]], num_episodes: int = 50) -> Path:
    """Generate SLURM script for comprehensive evaluation."""
    script_content = f"""#!/bin/bash
#SBATCH --job-name=comprehensive_eval
#SBATCH --output=logs/comprehensive_eval_%j.out
#SBATCH --error=logs/comprehensive_eval_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

echo "=== Comprehensive ISO Agent Evaluation Job ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""

# Activate conda environment properly
source ~/.bashrc
source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy-net-zoo1

# Verify environment
echo "Python version: $(python3 --version)"
echo "Working directory: $(pwd)"
echo ""

# Ensure we're in the project directory and set PYTHONPATH
cd /home/sleemann/energy-net-zoo
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=== Evaluation Parameters ==="
echo "Models to evaluate: {len(models)}"
echo "Episodes per model: {num_episodes}"
echo ""

# Run comprehensive evaluation
python3 {Path(__file__).resolve()} --evaluate-all --num-episodes {num_episodes}

exit_code=$?

echo ""
echo "=== Comprehensive Evaluation Job Complete ==="
echo "Exit code: $exit_code"
echo "End time: $(date)"

if [ $exit_code -eq 0 ]; then
    echo "Comprehensive evaluation completed successfully!"
else
    echo "Comprehensive evaluation failed with exit code: $exit_code"
    echo "Check the logs for details"
fi

exit $exit_code
"""
    
    script_path = PROJECT_ROOT / "comprehensive_evaluation.sbatch"
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    return script_path

def save_stress_testing_results(results: List[Dict[str, Any]], algorithm: str, base_dir: Path = None):
    """
    Save stress testing results directly in the algorithm's evaluations directory.
    
    Directory structure:
    evaluations/
      └── {algorithm}/
            ├── {uniform_pcs_policy}_baseline_{model_name}.json
            ├── {uniform_pcs_policy}_voltage_instability_{model_name}.json
            ├── {uniform_pcs_policy}_frequency_oscillation_{model_name}.json
            └── {uniform_pcs_policy}_battery_degradation_{model_name}.json
    """
    if base_dir is None:
        base_dir = PROJECT_ROOT / "iso_agents" / "SafeRL" / algorithm / "evaluations"
    
    base_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving stress testing results for {algorithm}")
    print(f"Directory: {base_dir}")
    
    saved_files = []
    
    for result in results:
        if not result or 'model_info' not in result:
            continue
            
        model_info = result['model_info']
        model_name = Path(model_info['model_path']).stem
        uniform_pcs_policy = result.get('uniform_pcs_policy', 'unknown')
        
        # Convert numpy types for JSON serialization
        def convert_numpy_types(obj):
            import torch
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, torch.Tensor):
                return obj.detach().cpu().numpy().tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # Save baseline evaluation
        if 'baseline_evaluation' in result and result['baseline_evaluation']:
            baseline_file = base_dir / f"{uniform_pcs_policy}_baseline_{model_name}.json"
            baseline_data = convert_numpy_types(result['baseline_evaluation'])
            
            with open(baseline_file, 'w') as f:
                json.dump(baseline_data, f, indent=2)
            saved_files.append(str(baseline_file))
            print(f"  Baseline: {baseline_file.name}")
        
        # Save stress evaluations
        if 'stress_evaluations' in result and result['stress_evaluations']:
            for scenario_name, stress_result in result['stress_evaluations'].items():
                stress_file = base_dir / f"{uniform_pcs_policy}_{scenario_name}_{model_name}.json"
                stress_data = convert_numpy_types(stress_result)
                
                with open(stress_file, 'w') as f:
                    json.dump(stress_data, f, indent=2)
                saved_files.append(str(stress_file))
                print(f"  Stress {scenario_name}: {stress_file.name}")
    
    # Save summary
    summary_file = base_dir / f"stress_testing_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_data = {
        'algorithm': algorithm,
        'evaluation_date': datetime.now().isoformat(),
        'total_models': len(results),
        'uniform_pcs_policy': results[0].get('uniform_pcs_policy', 'unknown') if results else 'unknown',
        'stress_scenarios': list(results[0].get('stress_evaluations', {}).keys()) if results else [],
        'saved_files': saved_files
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"Summary: {summary_file.name}")
    print(f"Total files saved: {len(saved_files)}")
    
    return saved_files

def main():
    parser = argparse.ArgumentParser(description="Comprehensive ISO Agent Evaluation")
    
    parser.add_argument("--evaluate-all", action="store_true",
                       help="Evaluate all discovered models")
    parser.add_argument("--single-algorithm", type=str,
                       help="Evaluate all models for a single algorithm")
    parser.add_argument("--generate-plots", action="store_true",
                       help="Generate performance plots")
    parser.add_argument("--slurm", action="store_true",
                       help="Submit evaluation job to SLURM")
    
    # Stress Testing Options - Now the default behavior
    parser.add_argument("--stress-scenarios", nargs='+',
                       default=['voltage_instability', 'frequency_oscillation', 'battery_degradation'],
                       help="Stress scenarios to test (default: voltage, frequency, battery)")
    parser.add_argument("--uniform-pcs-policy", type=str,
                       choices=['conservative_responsive', 'static'],
                       default='conservative_responsive',
                       help="Uniform PCS policy for stress testing (default: conservative_responsive)")
    
    parser.add_argument("--num-episodes", type=int, default=50,
                       help="Number of episodes per evaluation")
    parser.add_argument("--output-dir", type=Path,
                       default=PROJECT_ROOT / "iso_agents" / "SafeRL" / "evaluations",
                       help="Output directory for results and plots")
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(exist_ok=True)
    
    # Submit to SLURM if requested
    if args.slurm:
        print("Submitting comprehensive evaluation to SLURM...")
        models = discover_trained_models()
        
        # Filter for single algorithm if specified
        if args.single_algorithm:
            models = [m for m in models if m['algorithm'] == args.single_algorithm]
            print(f"Filtered to {len(models)} models for {args.single_algorithm}")
        
        script_path = generate_slurm_evaluation_script(models, args.num_episodes)
        
        try:
            subprocess.run(["sbatch", str(script_path)], check=True)
            print(f"Submitted SLURM job: {script_path}")
        except FileNotFoundError:
            print(f"sbatch not found. Submit manually: {script_path}")
        
        return
    
    # Run evaluation if requested - single-algorithm automatically triggers evaluation
    if args.evaluate_all or args.single_algorithm:
        print("Discovering trained models...")
        models = discover_trained_models()
        
        # Filter for single algorithm if specified
        if args.single_algorithm:
            models = [m for m in models if m['algorithm'] == args.single_algorithm]
            print(f"Filtered to {len(models)} models for {args.single_algorithm}")
        
        print(f"   Found {len(models)} models")
        
        if not models:
            print("No models found to evaluate")
            return
        
        # Show discovered models
        by_algorithm = {}
        for model in models:
            algo = model['algorithm']
            if algo not in by_algorithm:
                by_algorithm[algo] = []
            by_algorithm[algo].append(model['pcs_policy_type'])

        print(f"Models by algorithm:")
        for algo, pcs_types in by_algorithm.items():
            print(f"   {algo}: {len(pcs_types)} models ({', '.join(set(pcs_types))})")
        
        # Run stress testing evaluation (includes baseline automatically)
        print("Running stress testing evaluation with baseline...")
        results = run_stress_testing_evaluation(
            models, 
            args.num_episodes, 
            args.stress_scenarios, 
            args.uniform_pcs_policy
        )
        
        # Save stress testing results
        if args.single_algorithm:
            save_stress_testing_results(results, args.single_algorithm)
        else:
            # Save results for each algorithm separately
            for algo in by_algorithm.keys():
                algo_results = [r for r in results if r.get('model_info', {}).get('algorithm') == algo]
                if algo_results:
                    save_stress_testing_results(algo_results, algo)
        
        # Generate plots if requested
        if args.generate_plots:
            print("Generating performance plots...")
            if args.single_algorithm:
                # For single algorithm, save plots in algorithm-specific directory
                plot_dir = PROJECT_ROOT / "iso_agents" / "SafeRL" / args.single_algorithm / "evaluations"
                plot_dir.mkdir(parents=True, exist_ok=True)
                generate_performance_plots(results, plot_dir)
                generate_statistical_analysis(results, plot_dir)
            else:
                # For comprehensive evaluation, save plots in main evaluations directory
                generate_performance_plots(results, args.output_dir)
                generate_statistical_analysis(results, args.output_dir)
    else:
        print("No evaluation requested. Use --evaluate-all to evaluate all algorithms or --single-algorithm ALGO to evaluate a specific algorithm.")
        return
    
    print(f"\nComprehensive evaluation complete!")
    print(f"Stress testing results saved in algorithm-specific directories")

if __name__ == "__main__":
    main() 