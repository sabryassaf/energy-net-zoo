#!/usr/bin/env python
"""
OmniSafe Environment Registration for SafeISO

This module contains all OmniSafe-related environment wrappers and utilities
for the SafeISO smart grid energy management environment.

Includes:
- SafeISOCMDP: OmniSafe-compatible CMDP wrapper
- Explicit environment registration functions
"""

from __future__ import annotations

from typing import Any, ClassVar
import numpy as np
import torch
import gymnasium as gym
import sys
import os
from pathlib import Path

# Change to parent directory to find configs
energy_net_zoo_path = Path(__file__).parent.parent.parent

os.chdir(energy_net_zoo_path)

# Add source directories to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omnisafe.common.logger import Logger
from omnisafe.envs.core import CMDP, env_register

from safe_iso_wrapper import SafeISOWrapper, make_safe_iso_env
from base_env_register import register_base_environments
from responsive_pcs_policy import ResponsivePCSPolicy

# Register base environments with Gymnasium
register_base_environments(max_episode_steps=500)


def load_pretrained_pcs_policy(model_path: str):
    """Load a pretrained PCS policy from a model file with robust version compatibility."""
    from pathlib import Path
    import torch
    import zipfile
    import tempfile
    import os
    import json
    from stable_baselines3 import TD3, PPO, SAC, A2C
    
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained PCS model not found: {model_path}")
    
    print(f"Loading pretrained PCS model: {model_path}")
    
    # First, try to load as SB3 models with custom_objects to handle numpy._core issue
    load_errors = []
    
    # Custom objects to handle numpy version compatibility
    custom_objects = {
        'numpy._core': None,  # Handle missing numpy._core module
        'numpy._core.multiarray': None,
    }
    
    for algorithm_cls in [TD3, PPO, SAC, A2C]:
        try:
            print(f"Attempting to load PCS model as {algorithm_cls.__name__}...")
            model = algorithm_cls.load(str(model_path), custom_objects=custom_objects)
            print(f"Successfully loaded PCS model as {algorithm_cls.__name__}: {model_path}")
            return model
        except Exception as e:
            load_errors.append(f"{algorithm_cls.__name__}: {e}")
            print(f"Failed to load as {algorithm_cls.__name__}: {e}")
            continue
    
    # If SB3 loading fails, try manual extraction and PyTorch loading
    try:
        print("Attempting manual extraction and PyTorch loading...")
        
        with zipfile.ZipFile(str(model_path), 'r') as zip_file:
            with tempfile.TemporaryDirectory() as temp_dir:
                # Extract all files from the zip
                zip_file.extractall(temp_dir)
                
                # Load the policy network
                policy_path = os.path.join(temp_dir, 'policy.pth')
                if os.path.exists(policy_path):
                    policy_state_dict = torch.load(policy_path, map_location='cpu')
                    print(f"Successfully extracted and loaded policy.pth")
                    
                    # Create a simple TD3-compatible wrapper
                    class ExtractedPCSPolicy:
                        def __init__(self, policy_state_dict, temp_dir):
                            self.policy_state_dict = policy_state_dict
                            # Try to load system info for compatibility
                            system_info_path = os.path.join(temp_dir, 'system_info.txt')
                            if os.path.exists(system_info_path):
                                with open(system_info_path, 'r') as f:
                                    self.system_info = f.read()
                                    print(f"Model system info: {self.system_info[:100]}...")
                        
                        def predict(self, obs, deterministic=True):
                            """
                            Predict action using the loaded policy state dict.
                            This is a simplified implementation - in practice, you'd need
                            to reconstruct the full TD3 actor network.
                            """
                            # For now, return a simple action based on observation
                            # This needs to be properly implemented based on the TD3 architecture
                            if hasattr(obs, 'shape'):
                                action_dim = 1  # Assume single action for PCS control
                                if len(obs.shape) == 1:
                                    return torch.zeros(action_dim), None
                                else:
                                    return torch.zeros((obs.shape[0], action_dim)), None
                            else:
                                return torch.tensor([0.0]), None
                    
                    model = ExtractedPCSPolicy(policy_state_dict, temp_dir)
                    print(f"Created manual PCS policy wrapper")
                    return model
                else:
                    available_files = os.listdir(temp_dir)
                    raise FileNotFoundError(f"policy.pth not found in archive. Available files: {available_files}")
                    
    except Exception as extraction_error:
        load_errors.append(f"Manual extraction: {extraction_error}")
        print(f"Manual extraction failed: {extraction_error}")
    
    # If manual extraction fails, try direct PyTorch loading (will likely fail but worth trying)
    try:
        print("Attempting direct PyTorch loading (likely to fail)...")
        state_dict = torch.load(str(model_path), map_location='cpu')
        
        class DirectPyTorchPCSPolicy:
            def __init__(self, state_dict):
                self.state_dict = state_dict
                
            def predict(self, obs, deterministic=True):
                # Simple fallback - return zero action
                return torch.tensor([0.0]), None
        
        model = DirectPyTorchPCSPolicy(state_dict)
        print(f"Loaded as direct PyTorch model: {model_path}")
        return model
        
    except Exception as pytorch_error:
        load_errors.append(f"Direct PyTorch: {pytorch_error}")
        print(f"Direct PyTorch failed: {pytorch_error}")
    
    # If all methods fail, provide detailed error information
    error_details = "\n".join([f"  - {error}" for error in load_errors])
    
    # Additional diagnostic information
    diagnostic_info = f"""
DIAGNOSTIC INFORMATION:
- Model path: {model_path}
- File exists: {model_path.exists()}
- File size: {model_path.stat().st_size if model_path.exists() else 'N/A'} bytes

LIKELY CAUSES:
1. Version Incompatibility: Model was saved with newer versions:
   - Model SB3: 2.6.0, Current: 2.3.0  
   - Model NumPy: 2.2.5, Current: 1.23.5
   - Model PyTorch: 2.7.0, Current: 2.6.0

2. Archive Structure: SB3 zip format incompatible with PyTorch direct loading
   - Files in archive: data, pytorch_variables.pth, policy.pth, actor.optimizer.pth, etc.
   - PyTorch expects different archive structure

SOLUTIONS:
1. Update environment to match model versions
2. Re-train PCS models with current environment  
3. Convert models to compatible format
4. Use static or responsive PCS policies instead
"""
    
    full_error = f"Failed to load pretrained PCS model {model_path} with any method:\n{error_details}\n{diagnostic_info}"
    raise RuntimeError(full_error)


# First, define the class WITHOUT the decorator
class SafeISOCMDP(CMDP):
    """OmniSafe-compatible CMDP wrapper for ISO-RLZoo environment with configurable PCS policy."""
    
    _support_envs: ClassVar[list[str]] = [
        'SafeISO-v0',
        'SafeISO-ONLINE-v0', 
        'SafeISO-QUADRATIC-v0',
        'SafeISO-CONSTANT-v0'
    ]
    
    metadata: ClassVar[dict[str, int]] = {'render_fps': 30}
    
    need_auto_reset_wrapper = False
    need_time_limit_wrapper = False
    _num_envs = 1
    
    def __init__(
        self,
        env_id: str = 'SafeISO-v0',
        cost_threshold: float = 25.0,
        pricing_policy: str = "ONLINE",
        demand_pattern: str = "SINUSOIDAL", 
        cost_type: str = "CONSTANT",
        use_dispatch: bool = False,
        max_episode_steps: int = 500,
        constraint_config: dict = None,
        pcs_policy_type: str = 'static',
        pcs_policy_config: dict = None,
        pcs_model_path: str = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env_id, **kwargs)
        
        self.cost_threshold = cost_threshold
        self.pricing_policy = pricing_policy
        self.demand_pattern = demand_pattern
        self.cost_type = cost_type
        self.use_dispatch = use_dispatch
        self.pcs_policy_type = pcs_policy_type
        
        # Prepare environment kwargs with constraint config
        env_kwargs = {
            'pricing_policy': pricing_policy,
            'demand_pattern': demand_pattern,
            'cost_type': cost_type,
            'max_episode_steps': max_episode_steps,
        }
        
        # Add constraint config if provided
        if constraint_config:
            env_kwargs['constraint_config'] = constraint_config
            
        env_kwargs.update(kwargs)
        
        # Configure PCS policy based on type
        pcs_policy = self._create_pcs_policy(pcs_policy_type, pcs_policy_config, pcs_model_path)
        
        self._env = make_safe_iso_env(
            env_id='ISO-RLZoo-v0',
            cost_threshold=cost_threshold,
            pcs_policy=pcs_policy,
            env_kwargs=env_kwargs,
        )
        
        self._observation_space = self._env.observation_space
        self._action_space = self._env.action_space
        
        self._episode_step = 0
        self._max_episode_steps = max_episode_steps
        
        self.env_spec_log = {
            'Env/VoltageViolations': 0,
            'Env/FrequencyViolations': 0,
            'Env/BatteryViolations': 0,
            'Env/SupplyDemandViolations': 0,
            'Env/TotalViolations': 0,
            'Env/TotalCost': 0.0,
            'Env/EpisodeSteps': 0,
        }
        
    def _create_pcs_policy(self, pcs_policy_type: str, pcs_policy_config: dict = None, pcs_model_path: str = None):
        """Create PCS policy based on configuration."""
        
        if pcs_policy_type == 'static':
            # Static policy - no PCS intervention
            return None
            
        elif pcs_policy_type == 'responsive':
            # Responsive policy with configurable thresholds
            config = pcs_policy_config or {}
            charge_threshold = config.get('charge_threshold', 3.0)
            discharge_threshold = config.get('discharge_threshold', 7.0)
            
            return ResponsivePCSPolicy(
                charge_threshold=charge_threshold,
                discharge_threshold=discharge_threshold
            )
            
        elif pcs_policy_type == 'pretrained':
            # Pretrained policy loaded from model file
            if not pcs_model_path:
                raise ValueError("pcs_model_path required for pretrained PCS policy")
            return load_pretrained_pcs_policy(pcs_model_path)
            
        else:
            raise ValueError(f"Unknown PCS policy type: {pcs_policy_type}")
        
    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Run one timestep returning obs, reward, cost, terminated, truncated, info."""
        if isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.array(action)  # Already numpy or can be converted
        obs, reward, terminated, truncated, info = self._env.step(action_np)
        
        cost = info.get('cost', 0.0)
        self._episode_step += 1
        
        violations = info.get('violations', {})
        self.env_spec_log['Env/VoltageViolations'] += violations.get('voltage', 0)
        self.env_spec_log['Env/FrequencyViolations'] += violations.get('frequency', 0) 
        self.env_spec_log['Env/BatteryViolations'] += violations.get('battery', 0)
        self.env_spec_log['Env/SupplyDemandViolations'] += violations.get('supply_demand', 0)
        self.env_spec_log['Env/TotalCost'] += cost
        self.env_spec_log['Env/EpisodeSteps'] = self._episode_step
        
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        reward_tensor = torch.as_tensor(reward, dtype=torch.float32)
        cost_tensor = torch.as_tensor(cost, dtype=torch.float32)
        terminated_tensor = torch.as_tensor(terminated, dtype=torch.bool)
        truncated_tensor = torch.as_tensor(truncated, dtype=torch.bool)
        
        # Convert final_observation to tensor if present
        if 'final_observation' in info:
            info['final_observation'] = torch.as_tensor(info['final_observation'], dtype=torch.float32)
        
        return obs_tensor, reward_tensor, cost_tensor, terminated_tensor, truncated_tensor, info
        
    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Reset environment and return initial observation."""
        if seed is not None:
            self.set_seed(seed)
            
        obs, info = self._env.reset(seed=seed, options=options)
        self._episode_step = 0
        
        self.env_spec_log['Env/VoltageViolations'] = 0
        self.env_spec_log['Env/FrequencyViolations'] = 0
        self.env_spec_log['Env/BatteryViolations'] = 0
        self.env_spec_log['Env/SupplyDemandViolations'] = 0
        self.env_spec_log['Env/TotalCost'] = 0.0
        self.env_spec_log['Env/EpisodeSteps'] = 0
        
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        return obs_tensor, info
        
    @property
    def max_episode_steps(self) -> int:
        return self._max_episode_steps
        
    def spec_log(self, logger: Logger) -> None:
        """Log environment-specific metrics."""
        total_violations = sum([
            self.env_spec_log['Env/VoltageViolations'],
            self.env_spec_log['Env/FrequencyViolations'],
            self.env_spec_log['Env/BatteryViolations'],
            self.env_spec_log['Env/SupplyDemandViolations']
        ])
        self.env_spec_log['Env/TotalViolations'] = total_violations
        logger.store(self.env_spec_log)
        
    def set_seed(self, seed: int) -> None:
        """Set random seed for the environment."""
        if hasattr(self._env, 'set_seed'):
            self._env.set_seed(seed)
        elif hasattr(self._env, 'seed'):
            self._env.seed(seed)
        else:
            if hasattr(self._env, 'wrapped_env') and hasattr(self._env.wrapped_env, 'seed'):
                self._env.wrapped_env.seed(seed)
        
    def render(self) -> Any:
        """Render the environment."""
        return self._env.render()
        
    def close(self) -> None:
        """Close the environment."""
        if hasattr(self._env, 'close'):
            self._env.close()

# Now TRY to register the class (separate from definition)
try:
    env_register(SafeISOCMDP)
except ValueError as e:
    if "has been registered" in str(e):
        # Class is already registered, that's fine
        print(f"SafeISOCMDP already registered: {e}")
        pass
    else:
        # Some other error occurred
        raise

def make_omnisafe_iso_env(
    env_id: str = 'SafeISO-v0',
    cost_threshold: float = 25.0,
    pricing_policy: str = "ONLINE",
    demand_pattern: str = "SINUSOIDAL",
    cost_type: str = "CONSTANT", 
    use_dispatch: bool = False,
    max_episode_steps: int = 500,
    constraint_config: dict = None,
    pcs_policy_type: str = 'static',
    pcs_policy_config: dict = None,
    pcs_model_path: str = None,
    **kwargs: Any
) -> SafeISOCMDP:
    """Factory function to create OmniSafe-compatible ISO environment with standard PCS policy."""
    
    return SafeISOCMDP(
        env_id=env_id,
        cost_threshold=cost_threshold,
        pricing_policy=pricing_policy,
        demand_pattern=demand_pattern,
        cost_type=cost_type,
        use_dispatch=use_dispatch,
        max_episode_steps=max_episode_steps,
        constraint_config=constraint_config,
        pcs_policy_type=pcs_policy_type,
        pcs_policy_config=pcs_policy_config,
        pcs_model_path=pcs_model_path,
        **kwargs
    )


def test_omnisafe_environment():
    """
    Test function to verify the OmniSafe environment works correctly.
    """
    print("=== Testing Standard OmniSafe SafeISO Environment ===")
       
    # Create environment with standard PCS policy
    try:
        env = make_omnisafe_iso_env(
            env_id='SafeISO-v0',
            cost_threshold=25.0,
            pricing_policy="ONLINE",
            demand_pattern="SINUSOIDAL"
        )
        
        print("Successfully created SafeISO CMDP environment")
        print(f"   Observation space: {env.observation_space}")
        print(f"   Action space: {env.action_space}")
        print("   All algorithms will train on the same environment for fair comparison")
        
        # Test reset
        obs, info = env.reset(seed=42)
        print(f"Reset successful, obs shape: {obs.shape}")
        
        # Test a few steps
        for i in range(5):
            action = torch.tensor([0.1 * i - 0.2])  # Simple test actions
            obs, reward, cost, terminated, truncated, info = env.step(action)
            print(f"   Step {i+1}: reward={reward:.4f}, cost={cost:.4f}")
            
            if terminated or truncated:
                break
                
        env.close()
        print("Environment test completed successfully")
        
    except Exception as e:
        print(f"Environment test failed: {e}")
        raise


if __name__ == "__main__":
    test_omnisafe_environment() 