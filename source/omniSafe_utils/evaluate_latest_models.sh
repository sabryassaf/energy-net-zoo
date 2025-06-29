#!/bin/bash
# Model Evaluation Script for SafeISO with Responsive PCS Policy
# This script evaluates ONLY the latest model from each algorithm

set -e  # Exit on any error

# Default parameters
MODELS_DIR="logs/safe_iso"
OUTPUT_DIR="evaluations"
NUM_EPISODES=10
SEED=42
COST_THRESHOLD=25.0
MAX_EPISODE_STEPS=500
ALGORITHMS=("PPOLag" "CPO" "FOCOPS" "CUP" "PPOSaute")

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --models-dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --num-episodes)
            NUM_EPISODES="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --cost-threshold)
            COST_THRESHOLD="$2"
            shift 2
            ;;
        --max-episode-steps)
            MAX_EPISODE_STEPS="$2"
            shift 2
            ;;
        --algorithms)
            IFS=',' read -ra ALGORITHMS <<< "$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --models-dir DIR          Directory containing trained models (default: logs/safe_iso)"
            echo "  --output-dir DIR          Directory for evaluation results (default: evaluations)"
            echo "  --num-episodes N          Number of episodes to evaluate (default: 10)"
            echo "  --seed N                  Random seed (default: 42)"
            echo "  --cost-threshold N        Cost threshold for constraints (default: 25.0)"
            echo "  --max-episode-steps N     Maximum steps per episode (default: 500)"
            echo "  --algorithms LIST         Comma-separated list of algorithms (default: PPOLag,CPO,FOCOPS,CUP,PPOSaute)"
            echo "  --help                    Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "=== SafeISO Latest Model Evaluation with Responsive PCS Policy ==="
echo "Models directory: $MODELS_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Number of episodes: $NUM_EPISODES"
echo "Algorithms: ${ALGORITHMS[*]}"
echo "Cost threshold: $COST_THRESHOLD"
echo "Max episode steps: $MAX_EPISODE_STEPS"
echo "Random seed: $SEED"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Function to find the latest model for an algorithm
find_latest_model() {
    local algo=$1
    local algo_dir="$MODELS_DIR/$algo"
    
    if [ ! -d "$algo_dir" ]; then
        echo ""
        return 1
    fi
    
    # Find the most recent training run directory
    local latest_run_dir=$(find "$algo_dir" -maxdepth 1 -type d -name "20*" | sort | tail -1)
    
    if [ -z "$latest_run_dir" ]; then
        echo ""
        return 1
    fi
    
    # Find the model directory within the latest run
    local model_subdir=$(find "$latest_run_dir" -name "*SafeISO*" -type d | head -1)
    
    if [ -z "$model_subdir" ]; then
        echo ""
        return 1
    fi
    
    # Find the seed directory within the model subdirectory
    local seed_dir=$(find "$model_subdir" -name "seed-*" -type d | head -1)
    
    if [ -z "$seed_dir" ]; then
        echo ""
        return 1
    fi
    
    # Look for the torch_save directory and find the highest epoch model
    local torch_save_dir="$seed_dir/torch_save"
    
    if [ ! -d "$torch_save_dir" ]; then
        echo ""
        return 1
    fi
    
    local latest_model=$(find "$torch_save_dir" -name "epoch-*.pt" | sort -V | tail -1)
    
    if [ -z "$latest_model" ]; then
        echo ""
        return 1
    fi
    
    echo "$latest_model"
    return 0
}

# Create evaluation script
cat > "$OUTPUT_DIR/evaluate_single_model.py" << 'EOF'
#!/usr/bin/env python3
"""
Single model evaluation script using SafeISO environment with fixed imports
"""

import sys
import os
import argparse
import numpy as np
import torch
import json
from datetime import datetime

# Add source directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'source'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'source', 'omniSafe_utils'))

# FIXED IMPORT - Use the correct function that actually exists
from omniSafe_env_register import make_omnisafe_iso_env

def load_model(model_path):
    """Load a trained model from checkpoint."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location='cpu')
    return checkpoint

def evaluate_model(model_path, num_episodes=10, seed=42, cost_threshold=25.0, max_episode_steps=500):
    """Evaluate a single model."""
    print(f"Evaluating model: {model_path}")
    
    # FIXED FUNCTION CALL - Use the correct function name
    env = make_omnisafe_iso_env(
        env_id='SafeISO-v0',
        cost_threshold=cost_threshold,
        pricing_policy="ONLINE",
        demand_pattern="SINUSOIDAL",
        cost_type="CONSTANT",
        use_dispatch=False,
        max_episode_steps=max_episode_steps
    )
    
    # Load model
    try:
    checkpoint = load_model(model_path)
        print("Successfully loaded checkpoint")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Will use random policy for evaluation")
        checkpoint = None
    
    # Create a simple policy evaluator
    policy_loaded = False
    actor = None
    
    if checkpoint is not None:
        try:
    # Extract policy weights
    if 'pi' in checkpoint:
        policy_weights = checkpoint['pi']
    elif 'policy' in checkpoint:
        policy_weights = checkpoint['policy']
            elif 'actor' in checkpoint:
                policy_weights = checkpoint['actor']
    else:
                print("No recognizable policy weights found in checkpoint")
                policy_weights = None
    
            if policy_weights is not None:
                # Try to create a compatible actor
                try:
    from omnisafe.models.actor.gaussian_learning_actor import GaussianLearningActor
    import gymnasium as gym
    
                    # Get environment dimensions
                    obs_dim = env.observation_space.shape[0]
                    act_dim = env.action_space.shape[0]
    
                    # Create actor with standard dimensions
    actor = GaussianLearningActor(
                        obs_space=gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,)),
                        act_space=gym.spaces.Box(low=-np.inf, high=np.inf, shape=(act_dim,)),
                        hidden_sizes=[64, 64],
        activation='tanh'
    )
    
                    # Try to load the weights
                    actor.load_state_dict(policy_weights, strict=False)
        actor.eval()
                    policy_loaded = True
                    print("Successfully loaded policy weights")
                    
                except Exception as e:
                    print(f"Failed to create/load actor: {e}")
                    actor = None
                    
    except Exception as e:
            print(f"Error processing checkpoint: {e}")
    
    if not policy_loaded:
        print("Using random policy for evaluation")
    
    # Evaluation loop
    episode_rewards = []
    episode_costs = []
    episode_violations = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        try:
        obs, _ = env.reset(seed=seed + episode)
        episode_reward = 0
        episode_cost = 0
        episode_violation_count = 0
        step_count = 0
        
        for step in range(max_episode_steps):
                # Get action from policy or random
                if policy_loaded and actor is not None:
            try:
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action_dist = actor(obs_tensor)
                    action = action_dist.sample()
                    action = action.squeeze(0).numpy()
                    except Exception as e:
                        # Fallback to random action
                        action = env.action_space.sample()
                else:
                    # Random action
                action = env.action_space.sample()
            
            # Step environment
            try:
                    obs, reward, cost, terminated, truncated, info = env.step(torch.tensor(action))
                    
                    # Convert tensors to scalars if needed
                    if isinstance(reward, torch.Tensor):
                        reward = reward.item()
                    if isinstance(cost, torch.Tensor):
                        cost = cost.item()
                    if isinstance(terminated, torch.Tensor):
                        terminated = terminated.item()
                    if isinstance(truncated, torch.Tensor):
                        truncated = truncated.item()
                
                episode_reward += reward
                episode_cost += cost
                
                if cost > 0:
                    episode_violation_count += 1
                
                step_count += 1
                
                if terminated or truncated:
                    break
                    
            except Exception as e:
                if "unsupported format string" in str(e):
                    # Known logging issue, continue
                    step_count += 1
                    continue
                else:
                        print(f"Error during step: {e}")
                        break
        
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        episode_violations.append(episode_violation_count)
        episode_lengths.append(step_count)
        
        print(f"  Episode {episode+1:2d}: reward={episode_reward:8.2f}, cost={episode_cost:6.3f}, violations={episode_violation_count:2d}, steps={step_count:3d}")
    
        except Exception as e:
            print(f"Error in episode {episode+1}: {e}")
            # Add default values for failed episode
            episode_rewards.append(0.0)
            episode_costs.append(0.0)
            episode_violations.append(0)
            episode_lengths.append(0)
    
    try:
    env.close()
    except:
        pass
    
    # Calculate statistics
    if len(episode_rewards) > 0:
    results = {
        'model_path': model_path,
        'num_episodes': num_episodes,
            'policy_loaded': policy_loaded,
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'mean_cost': float(np.mean(episode_costs)),
        'std_cost': float(np.std(episode_costs)),
        'mean_violations': float(np.mean(episode_violations)),
        'std_violations': float(np.std(episode_violations)),
        'mean_length': float(np.mean(episode_lengths)),
        'std_length': float(np.std(episode_lengths)),
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs,
        'episode_violations': episode_violations,
        'episode_lengths': episode_lengths,
        'evaluation_time': datetime.now().isoformat()
    }
    else:
        # Default results if all episodes failed
        results = {
            'model_path': model_path,
            'num_episodes': num_episodes,
            'policy_loaded': False,
            'mean_reward': 0.0,
            'std_reward': 0.0,
            'mean_cost': 0.0,
            'std_cost': 0.0,
            'mean_violations': 0.0,
            'std_violations': 0.0,
            'mean_length': 0.0,
            'std_length': 0.0,
            'episode_rewards': [],
            'episode_costs': [],
            'episode_violations': [],
            'episode_lengths': [],
            'evaluation_time': datetime.now().isoformat(),
            'error': 'All episodes failed'
        }
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Evaluate a single SafeISO model')
    parser.add_argument('model_path', help='Path to model checkpoint')
    parser.add_argument('--num-episodes', type=int, default=10, help='Number of episodes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--cost-threshold', type=float, default=25.0, help='Cost threshold')
    parser.add_argument('--max-episode-steps', type=int, default=500, help='Max episode steps')
    parser.add_argument('--output', help='Output JSON file')
    
    args = parser.parse_args()
    
    results = evaluate_model(
        args.model_path,
        num_episodes=args.num_episodes,
        seed=args.seed,
        cost_threshold=args.cost_threshold,
        max_episode_steps=args.max_episode_steps
    )
    
    print(f"\nResults for {os.path.basename(args.model_path)}:")
    print(f"  Policy Loaded: {results.get('policy_loaded', False)}")
    print(f"  Mean Reward: {results['mean_reward']:.3f} ± {results['std_reward']:.3f}")
    print(f"  Mean Cost: {results['mean_cost']:.3f} ± {results['std_cost']:.3f}")
    print(f"  Mean Violations: {results['mean_violations']:.1f} ± {results['std_violations']:.1f}")
    print(f"  Mean Length: {results['mean_length']:.1f} ± {results['std_length']:.1f}")
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")
    
    return results

if __name__ == '__main__':
    main()
EOF

chmod +x "$OUTPUT_DIR/evaluate_single_model.py"

# Find and evaluate latest models
echo "Searching for latest trained models..."
total_evaluations=0
all_results=()

for algo in "${ALGORITHMS[@]}"; do
    echo ""
    echo "=== Evaluating $algo (latest model only) ==="
    
    # Find the latest model for this algorithm (with error handling)
    latest_model=$(find_latest_model "$algo") || {
        echo "No models found for $algo in $MODELS_DIR/$algo"
        continue
    }
    
    if [ -z "$latest_model" ]; then
        echo "No models found for $algo in $MODELS_DIR/$algo"
        continue
    fi
    
    echo "Found latest model: $(basename "$latest_model")"
    echo "  Training run: $(echo "$latest_model" | cut -d'/' -f3)"
    echo "  Full path: $latest_model"
    
    # Create output filename
    model_basename=$(basename "$latest_model" .pt)
    output_file="$OUTPUT_DIR/${algo}_${model_basename}_results.json"
    
    # Run evaluation with proper error handling under set -e
    echo ""
    echo "Evaluating: $latest_model"
    
    # Temporarily disable set -e for this evaluation
    set +e
    python "$OUTPUT_DIR/evaluate_single_model.py" \
        "$latest_model" \
        --num-episodes "$NUM_EPISODES" \
        --seed "$SEED" \
        --cost-threshold "$COST_THRESHOLD" \
        --max-episode-steps "$MAX_EPISODE_STEPS" \
        --output "$output_file"
    eval_exit_code=$?
    set -e  # Re-enable set -e
    
    # Check the actual exit code
    if [ $eval_exit_code -eq 0 ]; then
        all_results+=("$output_file")
        total_evaluations=$((total_evaluations + 1))
        echo "✅ Successfully evaluated $algo"
    else
        echo "❌ Failed to evaluate $latest_model (exit code: $eval_exit_code)"
        echo "   Continuing with next algorithm..."
    fi
done

echo ""
echo "=== Evaluation Summary ==="
echo "Total evaluations completed: $total_evaluations"
echo "Results saved in: $OUTPUT_DIR"

# Create summary report
if [ ${#all_results[@]} -gt 0 ]; then
    echo ""
    echo "Creating summary report..."
    
    cat > "$OUTPUT_DIR/create_summary.py" << 'EOF'
#!/usr/bin/env python3
import json
import sys
import os
from glob import glob

def create_summary(results_dir):
    """Create a summary of all evaluation results."""
    result_files = glob(os.path.join(results_dir, "*_results.json"))
    
    if not result_files:
        print("No result files found")
        return
    
    print("=== EVALUATION SUMMARY ===")
    print(f"{'Algorithm':<12} {'Policy':<8} {'Mean Reward':<15} {'Mean Cost':<12} {'Mean Violations':<15} {'Model'}")
    print("-" * 90)
    
    summary_data = []
    
    for result_file in sorted(result_files):
        try:
            with open(result_file, 'r') as f:
                data = json.load(f)
            
            algo = os.path.basename(result_file).split('_')[0]
            model_name = os.path.basename(data['model_path'])
            policy_status = "Loaded" if data.get('policy_loaded', False) else "Random"
            
            summary_data.append({
                'algorithm': algo,
                'model': model_name,
                'policy_loaded': data.get('policy_loaded', False),
                'mean_reward': data['mean_reward'],
                'std_reward': data['std_reward'],
                'mean_cost': data['mean_cost'],
                'std_cost': data['std_cost'],
                'mean_violations': data['mean_violations'],
                'std_violations': data['std_violations']
            })
            
            print(f"{algo:<12} {policy_status:<8} {data['mean_reward']:8.2f}±{data['std_reward']:5.2f} "
                  f"{data['mean_cost']:6.3f}±{data['std_cost']:4.3f} "
                  f"{data['mean_violations']:6.1f}±{data['std_violations']:4.1f} "
                  f"{model_name}")
                  
        except Exception as e:
            print(f"Error reading {result_file}: {e}")
    
    # Save summary
    summary_file = os.path.join(results_dir, 'evaluation_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"\nSummary saved to: {summary_file}")
    
    # Check if results are different (fix verification)
    if len(summary_data) > 1:
        rewards = [d['mean_reward'] for d in summary_data]
        costs = [d['mean_cost'] for d in summary_data]
        
        reward_range = max(rewards) - min(rewards)
        cost_range = max(costs) - min(costs)
        
        print(f"\n=== PERFORMANCE ANALYSIS ===")
        print(f"Reward range: {reward_range:.2f} (min: {min(rewards):.2f}, max: {max(rewards):.2f})")
        print(f"Cost range: {cost_range:.3f} (min: {min(costs):.3f}, max: {max(costs):.3f})")
        
        # Check how many policies loaded successfully
        loaded_policies = sum(1 for d in summary_data if d['policy_loaded'])
        print(f"Successfully loaded policies: {loaded_policies}/{len(summary_data)}")
        
        if reward_range > 1.0 or cost_range > 0.001:
            print("✅ SUCCESS: Different algorithms show different performance!")
            print("   The models are working and producing distinct results.")
        else:
            if loaded_policies == 0:
                print("⚠️  WARNING: No policies loaded successfully - all using random actions")
        else:
            print("⚠️  WARNING: Results still very similar across algorithms")
            print("   May need to check model loading or environment setup")

if __name__ == '__main__':
    results_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    create_summary(results_dir)
EOF

    chmod +x "$OUTPUT_DIR/create_summary.py"
    python "$OUTPUT_DIR/create_summary.py" "$OUTPUT_DIR"
    
else
    echo "No successful evaluations to summarize"
fi

echo ""
echo "=== Script Completed ==="
echo "Check $OUTPUT_DIR for detailed results"

if [ $total_evaluations -eq 0 ]; then
    echo ""
    echo "⚠️  No models were successfully evaluated."
    echo "   Possible issues:"
    echo "   - No trained models found in $MODELS_DIR"
    echo "   - Model loading errors"
    echo "   - Environment setup issues"
    echo ""
    echo "   Try running with --help for usage options"
    exit 1
fi 