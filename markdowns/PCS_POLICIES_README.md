# PCS Policies and Alternating Training Guide

This comprehensive guide explains the different Power Control System (PCS) policies available in the energy-net-zoo system and how to use alternating training between ISO and PCS agents.

## Table of Contents

1. [Overview](#overview)
2. [PCS Policy Types](#pcs-policy-types)
3. [Fixed PCS Policy](#fixed-pcs-policy)
4. [Responsive PCS Policy](#responsive-pcs-policy)
5. [Agent-Based PCS Policy](#agent-based-pcs-policy)
6. [Alternating Training Workflow](#alternating-training-workflow)
7. [Configuration and Usage](#configuration-and-usage)
8. [Technical Implementation Details](#technical-implementation-details)
9. [Troubleshooting](#troubleshooting)

## Overview

The energy-net-zoo system supports multiple approaches for controlling Power Control Systems (PCS), which manage battery energy storage systems in grid environments. Understanding these different policies is crucial for effective training and deployment of energy management agents.

### Key Concepts

- **ISO Agent**: Independent System Operator that manages grid dispatch and pricing
- **PCS Agent**: Power Control System that manages battery charging/discharging
- **Fixed Policy**: Predetermined, rule-based behavior (no learning)
- **Responsive Policy**: Rule-based but responsive to market conditions
- **Agent Policy**: Learned behavior through reinforcement learning

## PCS Policy Types

### 1. Fixed PCS Policy (Default in SafeISO)
- **Behavior**: Does nothing (neutral action)
- **Use Case**: ISO-only training, baseline comparisons
- **Location**: Built into energy-net library

### 2. Responsive PCS Policy (Custom Implementation)
- **Behavior**: Price-responsive battery management
- **Use Case**: Intelligent battery operation without training
- **Location**: `source/omniSafe_utils/responsive_pcs_policy.py`

### 3. Agent-Based PCS Policy (Learned)
- **Behavior**: Reinforcement learning trained policy
- **Use Case**: Optimal battery management through learning
- **Location**: Generated through training scripts

## Fixed PCS Policy

### What It Does

The fixed PCS policy is the **default behavior** used in the SafeISO training environment.

```python
def fixed_pcs_policy(observation):
    """
    Fixed PCS policy implementation
    
    Args:
        observation: [battery_level, time, buy_price, sell_price]
    
    Returns:
        action: Always 0.0 (no battery operation)
    """
    # IGNORES ALL INPUTS:
    # - battery_level: Current battery SOC
    # - time: Current time step  
    # - buy_price: Electricity purchase price
    # - sell_price: Electricity selling price
    
    return 0.0  # No charging, no discharging
```

### Key Characteristics

| Aspect | Behavior |
|--------|----------|
| **Battery Charging** | Never charges |
| **Battery Discharging** | Never discharges |
| **Price Response** | Ignores all prices |
| **SOC Management** | Maintains constant SOC |
| **Energy Arbitrage** | None |
| **Grid Support** | None |

### When It's Used

1. **SafeISO Training**: Default in `submit_training.sbatch`
2. **ISO-only scenarios**: When PCS functionality is disabled
3. **Baseline comparisons**: Performance without energy storage

### Technical Implementation

**Location**: `energy_net.alternating_wrappers.ISOEnvWrapper`

```python
# In ISOEnvWrapper.step() method:
if self.pcs_policy is not None:
    # Use provided policy
    pcs_action, _ = self.pcs_policy.predict(pcs_obs_batch, deterministic=True)
else:
    # Fixed policy: do nothing
    pcs_action = np.zeros(self.unwrapped.action_space["pcs"].shape)  # [0.0]
```

## Responsive PCS Policy

### What It Does

The ResponsivePCSPolicy implements intelligent, price-responsive battery management without requiring training.

```python
class ResponsivePCSPolicy:
    def __init__(self, 
                 charge_threshold=3.0,      # Charge when buy price < 3.0
                 discharge_threshold=7.0,   # Discharge when sell price > 7.0
                 max_charge_rate=1.0,       # Conservative charging rate
                 max_discharge_rate=1.0):   # Conservative discharge rate
```

### Algorithm Logic

```python
def predict(self, observation, deterministic=True):
    """
    Price-responsive PCS policy
    
    Args:
        observation: [battery_level, time, buy_price, sell_price]
    
    Returns:
        action: Battery action in [-1,1] range
    """
    battery_level, time, buy_price, sell_price = observation
    battery_soc = battery_level / 100.0
    
    action = 0.0  # Default: do nothing
    max_safe_action = 0.8  # Safety margin
    
    # CHARGE when buy price is low and battery not full
    if buy_price < self.charge_threshold and battery_soc < 0.9:
        charge_intensity = (self.charge_threshold - buy_price) / self.charge_threshold
        action = charge_intensity * max_safe_action * (self.max_charge_rate / 5.0)
    
    # DISCHARGE when sell price is high and battery not empty  
    elif sell_price > self.discharge_threshold and battery_soc > 0.1:
        discharge_intensity = (sell_price - self.discharge_threshold) / (10.0 - self.discharge_threshold)
        action = -discharge_intensity * max_safe_action * (self.max_discharge_rate / 5.0)
    
    return action, None
```

### Behavior Characteristics

| Condition | Action | Reasoning |
|-----------|--------|-----------|
| `buy_price < 3.0` AND `SOC < 90%` | **Charge** | Store cheap energy |
| `sell_price > 7.0` AND `SOC > 10%` | **Discharge** | Sell expensive energy |
| `3.0 ≤ prices ≤ 7.0` | **Hold** | Wait for better prices |
| `SOC ≤ 10%` | **No discharge** | Protect battery |
| `SOC ≥ 90%` | **No charge** | Prevent overcharge |

### Configuration Parameters

```python
# Default configuration
policy = ResponsivePCSPolicy(
    charge_threshold=3.0,     # $/MWh - charge below this price
    discharge_threshold=7.0,  # $/MWh - discharge above this price
    max_charge_rate=1.0,      # MW - maximum charging power
    max_discharge_rate=1.0    # MW - maximum discharging power
)

# Conservative configuration (safer operation)
conservative_policy = ResponsivePCSPolicy(
    charge_threshold=2.0,     # Lower threshold = less charging
    discharge_threshold=8.0,  # Higher threshold = less discharging
    max_charge_rate=0.5,      # Reduced power rates
    max_discharge_rate=0.5
)

# Aggressive configuration (more trading)
aggressive_policy = ResponsivePCSPolicy(
    charge_threshold=4.0,     # Higher threshold = more charging
    discharge_threshold=6.0,  # Lower threshold = more discharging
    max_charge_rate=2.0,      # Increased power rates
    max_discharge_rate=2.0
)
```

### Usage Example

```python
from source.omniSafe_utils.responsive_pcs_policy import ResponsivePCSPolicy

# Create responsive policy
pcs_policy = ResponsivePCSPolicy()

# Test the policy
observation = [50.0, 12.0, 2.5, 8.5]  # [battery%, time, buy_price, sell_price]
action, _ = pcs_policy.predict(observation)

# Action interpretation:
# action > 0: Charging (should charge due to low buy_price=2.5 < 3.0)
# action < 0: Discharging (should also discharge due to high sell_price=8.5 > 7.0)
# action = 0: Hold (neutral action)
```

## Agent-Based PCS Policy

### What It Does

Agent-based PCS policies are trained through reinforcement learning to optimize battery operations for maximum profit/efficiency.

### Training Process

```bash
# Train PCS agent using RL-Baselines3-Zoo
python -m rl_zoo3.train \
    --algo ppo \
    --env PCS-RLZoo-v0 \
    --gym-packages energy_net.env.register_envs \
    --n-timesteps 1000000 \
    --seed 42
```

### Learned Behaviors

Agent-based policies typically learn:

1. **Complex price patterns**: Beyond simple thresholds
2. **Temporal strategies**: Time-of-day optimization
3. **SOC management**: Optimal charge level maintenance
4. **Market dynamics**: Response to demand patterns
5. **Multi-objective optimization**: Balancing profit and grid stability

### Model Loading and Usage

```python
from stable_baselines3 import PPO

# Load trained PCS agent
pcs_agent = PPO.load("logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip")

# Use in environment
action, _ = pcs_agent.predict(observation, deterministic=True)
```

## Alternating Training Workflow

### Overview

Alternating training allows both ISO and PCS agents to learn optimal strategies by training them sequentially with fixed counterpart policies.

### Training Sequence

```
Iteration 1: Train ISO alone → Save ISO policy
Iteration 2: Train PCS with fixed ISO → Save PCS policy  
Iteration 3: Train ISO with fixed PCS → Save ISO policy
Iteration 4: Train PCS with fixed ISO → Save PCS policy
...
```

### Implementation Script

The `train_rlzoo_direct.sh` script implements this workflow:

```bash
#!/bin/bash
# Alternating training implementation

ITERATIONS=3
TIMESTEPS=1000000
SEED=42

# Phase 1: Train ISO agent alone
python -m rl_zoo3.train \
    --algo ppo \
    --env ISO-RLZoo-v0 \
    --n-timesteps $TIMESTEPS \
    --seed $SEED

# Get ISO model path
ISO_MODEL_PATH="logs/iso/ppo/run_1/ISO-RLZoo-v0.zip"

# Phase 2: Alternating training loop
for ((ITERATION=1; ITERATION<=$ITERATIONS; ITERATION++)); do
    
    # Train PCS with fixed ISO policy
    echo "Training PCS with fixed ISO policy..."
    python -m rl_zoo3.train \
        --algo ppo \
        --env PCS-RLZoo-v0 \
        --env-kwargs "iso_policy_path:'$ISO_MODEL_PATH'" \
        --n-timesteps $TIMESTEPS \
        --seed $SEED
    
    # Get PCS model path
    PCS_MODEL_PATH="logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip"
    
    # Train ISO with fixed PCS policy
    echo "Training ISO with fixed PCS policy..."
    python -m rl_zoo3.train \
        --algo ppo \
        --env ISO-RLZoo-v0 \
        --env-kwargs "pcs_policy_path:'$PCS_MODEL_PATH'" \
        --n-timesteps $TIMESTEPS \
        --seed $SEED
    
    # Update ISO model path for next iteration
    ISO_MODEL_PATH="logs/iso/ppo/run_1/ISO-RLZoo-v0.zip"
done
```

### Key Benefits

1. **Stability**: Each agent learns against a fixed, stable counterpart
2. **Convergence**: Gradual improvement through iterative refinement
3. **Specialization**: Each agent can focus on its specific objectives
4. **Modularity**: Policies can be trained and tested independently

### Training Progression

```
Initial State:
├── ISO: Random policy
└── PCS: Random policy

After Iteration 1:
├── ISO: Trained policy (vs neutral PCS)
└── PCS: Random policy

After Iteration 2:  
├── ISO: Trained policy (vs neutral PCS)
└── PCS: Trained policy (vs fixed ISO)

After Iteration 3:
├── ISO: Improved policy (vs trained PCS)
└── PCS: Trained policy (vs fixed ISO)

...converging to stable equilibrium
```

## Configuration and Usage

### Using Fixed PCS Policy (Default)

```python
# In SafeISO training - no additional configuration needed
# Fixed policy is used automatically when no pcs_policy is provided

from source.omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env

env = make_omnisafe_iso_env(
    env_id='ISO-RLZoo-v0',
    cost_threshold=25.0,
    # pcs_policy=None  # Uses fixed policy by default
)
```

### Using Responsive PCS Policy

```python
from source.omniSafe_utils.responsive_pcs_policy import create_responsive_pcs_policy
from source.omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env

# Create responsive policy
pcs_policy = create_responsive_pcs_policy(
    charge_threshold=3.0,
    discharge_threshold=7.0
)

# Use in environment
env = make_omnisafe_iso_env(
    env_id='ISO-RLZoo-v0',
    cost_threshold=25.0,
    pcs_policy=pcs_policy  # Use responsive policy
)
```

### Using Agent-Based PCS Policy

```python
from stable_baselines3 import PPO
from source.omniSafe_utils.omniSafe_env_register import make_omnisafe_iso_env

# Load trained agent
pcs_agent = PPO.load("logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip")

# Use in environment
env = make_omnisafe_iso_env(
    env_id='ISO-RLZoo-v0',
    cost_threshold=25.0,
    pcs_policy=pcs_agent  # Use trained agent
)
```

### Running Alternating Training

```bash
# Simple alternating training
./train_rlzoo_direct.sh

# With custom parameters
ITERATIONS=5 TIMESTEPS=2000000 ./train_rlzoo_direct.sh

# Monitor progress
tail -f logs/iso/ppo/run_1/progress.csv
tail -f logs/pcs/ppo/run_1/progress.csv
```

## Technical Implementation Details

### Environment Integration Points

#### 1. ISOEnvWrapper Integration

```python
class ISOEnvWrapper(gym.Wrapper):
    def __init__(self, env, pcs_policy=None):
        self.pcs_policy = pcs_policy  # Can be None, ResponsivePCSPolicy, or PPO agent
    
    def step(self, iso_action):
        # Get PCS action based on policy type
        if self.pcs_policy is not None:
            pcs_action, _ = self.pcs_policy.predict(pcs_obs, deterministic=True)
        else:
            pcs_action = np.zeros(1)  # Fixed policy: do nothing
        
        # Step environment with both actions
        return self.env.step({"iso": iso_action, "pcs": pcs_action})
```

#### 2. Action Space Compatibility

```python
# All PCS policies must output actions in the same format:
# - Shape: (1,) - single float value
# - Range: [discharge_rate_max, charge_rate_max] - typically [-10.0, +10.0]
# - Interpretation: 
#   * Positive values = charging
#   * Negative values = discharging  
#   * Zero = no action

# Fixed Policy
pcs_action = np.array([0.0])

# Responsive Policy  
pcs_action = np.array([calculated_action])

# Agent Policy
pcs_action, _ = agent.predict(observation)  # Returns (1,) array
```

#### 3. Observation Processing

```python
# PCS observation format: [battery_level, time, buy_price, sell_price]
def _get_pcs_observation(self):
    return np.array([
        self.battery_level,           # 0-100 (percentage)
        self.time,                    # 0.0-1.0 (normalized)
        self.current_buy_price,       # 0-20 ($/MWh typical)
        self.current_sell_price       # 0-20 ($/MWh typical)
    ])
```

### Policy Comparison Matrix

| Feature | Fixed Policy | Responsive Policy | Agent Policy |
|---------|-------------|------------------|--------------|
| **Training Required** | No | No | Yes |
| **Configuration** | None | Thresholds/rates | Hyperparameters |
| **Price Response** | None | Rule-based | Learned |
| **Adaptability** | None | Limited | High |
| **Complexity** | Minimal | Medium | High |
| **Performance** | Baseline | Good | Optimal* |
| **Deployment** | Immediate | Immediate | After training |
| **Interpretability** | Complete | High | Low |

*Optimal performance depends on training quality and environment conditions.

## Troubleshooting

### Common Issues and Solutions

#### 1. Policy Loading Errors

```bash
# Error: "Cannot load PCS policy from path"
# Solution: Check file path and ensure model was saved correctly
ls -la logs/pcs/ppo/run_1/
# Look for .zip files

# Verify model can be loaded
python -c "from stable_baselines3 import PPO; PPO.load('logs/pcs/ppo/run_1/PCS-RLZoo-v0.zip')"
```

#### 2. Action Space Mismatches

```python
# Error: "Action outside bounds"
# Solution: Ensure action scaling is correct

# Check action spaces
import gymnasium as gym
env = gym.make('PCS-RLZoo-v0')
print(f"PCS action space: {env.action_space}")

# Verify policy outputs
policy = ResponsivePCSPolicy()
obs = [50.0, 0.5, 3.0, 7.0]
action, _ = policy.predict(obs)
print(f"Policy action: {action}")
```

#### 3. Training Convergence Issues

```bash
# Monitor training progress
tensorboard --logdir logs/tensorboard/

# Check for common issues:
# - Learning rate too high/low
# - Insufficient exploration
# - Reward function problems
# - Environment termination issues
```

#### 4. ResponsivePCSPolicy Not Working

```python
# Debug responsive policy behavior
from source.omniSafe_utils.responsive_pcs_policy import ResponsivePCSPolicy

policy = ResponsivePCSPolicy()

# Test different scenarios
test_cases = [
    [50.0, 0.5, 2.0, 5.0],  # Low buy price - should charge
    [50.0, 0.5, 5.0, 8.0],  # High sell price - should discharge  
    [50.0, 0.5, 4.0, 6.0],  # Middle prices - should hold
    [10.0, 0.5, 1.0, 9.0],  # Low SOC - should not discharge
    [90.0, 0.5, 1.0, 9.0],  # High SOC - should not charge
]

for obs in test_cases:
    action, _ = policy.predict(obs)
    print(f"Obs: {obs} → Action: {action:.3f}")
```

### Performance Monitoring

```python
# Create simple evaluation script
def evaluate_pcs_policy(policy, num_episodes=10):
    env = gym.make('PCS-RLZoo-v0')
    
    total_rewards = []
    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        
        done = False
        while not done:
            action, _ = policy.predict(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            
        total_rewards.append(episode_reward)
    
    return {
        'mean_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'episodes': total_rewards
    }

# Compare policies
fixed_results = evaluate_pcs_policy(None)  # Fixed policy
responsive_results = evaluate_pcs_policy(ResponsivePCSPolicy())
agent_results = evaluate_pcs_policy(PPO.load("path/to/model.zip"))
```

### Best Practices

1. **Start Simple**: Begin with fixed policy, then responsive, then agent-based
2. **Validate Incrementally**: Test each policy type before moving to complex scenarios
3. **Monitor Training**: Use TensorBoard and logging for alternating training
4. **Save Frequently**: Checkpoint models during long training runs
5. **Compare Baselines**: Always compare against fixed and responsive policies
6. **Document Configuration**: Keep track of hyperparameters and training settings

This comprehensive guide should help you understand and effectively use the different PCS policies available in the energy-net-zoo system. Each approach has its strengths and appropriate use cases depending on your specific requirements and constraints. 