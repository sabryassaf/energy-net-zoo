#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Organizer for OmniSafe ISO Agents

Automatically organizes trained models into the iso_agents directory structure
to avoid retraining the same models. Supports both training functions and 
pretrained model imports.

Directory Structure:
iso_agents/
├── SafeRL/
│   ├── PPOLag/
│   │   ├── models/
│   │   │   ├── training_function_name_YYYYMMDD_HHMMSS.pt
│   │   │   └── pretrained_model_name_YYYYMMDD_HHMMSS.pt
│   │   ├── configs/
│   │   ├── logs/
│   │   └── model_info.json
│   └── ...other algorithms...
└── StandardRL/
    └── ...standard RL algorithms...
"""

import os
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union, List
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelOrganizer:
    """
    Organizes trained OmniSafe models into a structured directory hierarchy.
    """
    
    def __init__(self, base_dir: str = "iso_agents"):
        self.base_dir = Path(base_dir)
        self.safe_rl_dir = self.base_dir / "SafeRL"
        self.standard_rl_dir = self.base_dir / "StandardRL"
        
        # Ensure directories exist
        self._create_base_structure()
        
        # OmniSafe algorithms categorization
        self.omnisafe_algorithms = {
            "SafeRL": ["PPOLag", "CPO", "FOCOPS", "CUP", "PPOSaute", "TRPO-Lag", "PDO"],
            "StandardRL": ["PPO", "TRPO", "A2C", "SAC", "TD3", "DQN"]
        }
    
    def _create_base_structure(self):
        """Create the base directory structure."""
        self.base_dir.mkdir(exist_ok=True)
        self.safe_rl_dir.mkdir(exist_ok=True)
        self.standard_rl_dir.mkdir(exist_ok=True)
        
    
    def _get_algorithm_category(self, algorithm: str) -> str:
        """Determine if algorithm is SafeRL or StandardRL."""
        for category, algos in self.omnisafe_algorithms.items():
            if algorithm in algos:
                return category
        # Default to SafeRL for unknown OmniSafe algorithms
        return "SafeRL"
    
    def _get_algorithm_dir(self, algorithm: str) -> Path:
        """Get the directory path for a specific algorithm."""
        category = self._get_algorithm_category(algorithm)
        if category == "SafeRL":
            algo_dir = self.safe_rl_dir / algorithm
        else:
            algo_dir = self.standard_rl_dir / algorithm
        
        # Create algorithm directory structure
        algo_dir.mkdir(exist_ok=True)
        (algo_dir / "models").mkdir(exist_ok=True)
        (algo_dir / "configs").mkdir(exist_ok=True)
        (algo_dir / "logs").mkdir(exist_ok=True)
        (algo_dir / "evaluations").mkdir(exist_ok=True)
        
        return algo_dir
    
    def _generate_model_name(self, training_method: str, algorithm: str, 
                           config_hash: str = None, pcs_info: str = None) -> str:
        """Generate a unique model name based on training method, algorithm, and PCS policy info."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Build base name with PCS policy information
        base_parts = [training_method, algorithm]
        
        # Add PCS policy information if provided
        if pcs_info:
            base_parts.append(pcs_info)
        
        if config_hash:
            base_parts.append(config_hash[:8])
        
        base_parts.append(timestamp)
        
        return "_".join(base_parts)
    
    def _calculate_config_hash(self, config: Dict[str, Any]) -> str:
        """Calculate a hash of the training configuration."""
        # Sort config to ensure consistent hashing
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def _extract_pcs_info_from_config(self, training_config: Dict[str, Any]) -> str:
        """Extract PCS policy information from training config for filename."""
        pcs_policy_type = training_config.get('pcs_policy_type', 'unknown')
        
        if pcs_policy_type == 'static':
            return 'static_pcs'
        elif pcs_policy_type == 'responsive':
            charge_th = training_config.get('charge_threshold', 3.0)
            discharge_th = training_config.get('discharge_threshold', 7.0)
            
            # Determine responsive policy state based on thresholds
            if charge_th == 2.0 and discharge_th == 8.0:
                policy_state = 'conservative'
            elif charge_th == 3.0 and discharge_th == 7.0:
                policy_state = 'default'
            elif charge_th == 4.0 and discharge_th == 6.0:
                policy_state = 'aggressive'
            else:
                policy_state = f'custom_c{charge_th}_d{discharge_th}'
            
            return f'responsive_pcs_{policy_state}'
        elif pcs_policy_type == 'pretrained':
            # Extract setting name and model name from path
            pcs_model_path = training_config.get('pcs_model_path', '')
            if pcs_model_path:
                path_obj = Path(pcs_model_path)
                
                # Extract setting name from parent directory
                setting_name = 'unknown'
                if len(path_obj.parts) >= 2:
                    # Get the parent directory name (e.g., 'SettingFiveL')
                    setting_name = path_obj.parent.name
                
                # Extract model name from filename
                model_name = path_obj.stem
                # Remove common suffixes and clean up
                model_name = model_name.replace('_best', '').replace('.zip', '')
                
                return f'pretrained_pcs_{setting_name}_{model_name}'
        else:
            return f'{pcs_policy_type}_pcs'
    
    def _load_model_info(self, algo_dir: Path) -> Dict[str, Any]:
        """Load existing model info or create new one."""
        model_info_file = algo_dir / "model_info.json"
        
        if model_info_file.exists():
            with open(model_info_file, 'r') as f:
                existing_info = json.load(f)
                
            # Check if this is the old format (without 'models' key)
            if "models" not in existing_info:
                # Migrate old format to new format
                logger.info(f"Migrating old model_info.json format for {algo_dir.name}")
                
                # Create new format with the old info as the first model
                new_info = {
                    "algorithm": existing_info.get("algorithm", algo_dir.name),
                    "category": existing_info.get("category", self._get_algorithm_category(algo_dir.name)),
                    "models": [],
                    "created_date": existing_info.get("created_date", datetime.now().isoformat()),
                    "last_updated": datetime.now().isoformat()
                }
                
                # If there was a model in the old format, add it to the models list
                if "original_path" in existing_info:
                    old_model_entry = {
                        "model_name": f"legacy_model_{algo_dir.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        "original_path": existing_info["original_path"],
                        "organized_path": existing_info.get("organized_path", "unknown"),
                        "training_method": "legacy_import",
                        "algorithm": existing_info.get("algorithm", algo_dir.name),
                        "file_size": existing_info.get("file_size", 0),
                        "created_date": existing_info.get("created_date", datetime.now().isoformat()),
                        "config_hash": None,
                        "config_path": None,
                        "log_path": None,
                        "metadata": {
                            "migrated_from_old_format": True,
                            "load_error": existing_info.get("load_error"),
                            "modified_date": existing_info.get("modified_date")
                        }
                    }
                    new_info["models"].append(old_model_entry)
                
                # Save the migrated format
                self._save_model_info(algo_dir, new_info)
                return new_info
            else:
                # Already in new format
                return existing_info
        else:
            return {
                "algorithm": algo_dir.name,
                "category": self._get_algorithm_category(algo_dir.name),
                "models": [],
                "created_date": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }
    
    def _save_model_info(self, algo_dir: Path, model_info: Dict[str, Any]):
        """Save model info to JSON file."""
        model_info["last_updated"] = datetime.now().isoformat()
        model_info_file = algo_dir / "model_info.json"
        
        with open(model_info_file, 'w') as f:
            json.dump(model_info, f, indent=2)
    
    def organize_trained_model(self, 
                             original_model_path: str,
                             algorithm: str,
                             training_method: str,
                             training_config: Dict[str, Any] = None,
                             training_logs: Optional[str] = None,
                             model_metadata: Dict[str, Any] = None) -> str:
        """
        Organize a trained model into the proper directory structure.
        
        Args:
            original_model_path: Path to the original trained model
            algorithm: OmniSafe algorithm name (PPOLag, CPO, etc.)
            training_method: Method used for training (e.g., "omnisafe_train", "custom_function")
            training_config: Training configuration dictionary
            training_logs: Path to training logs (optional)
            model_metadata: Additional metadata about the model
            
        Returns:
            str: Path to the organized model
        """
        original_path = Path(original_model_path)
        if not original_path.exists():
            raise FileNotFoundError(f"Original model not found: {original_model_path}")
        
        # Get algorithm directory
        algo_dir = self._get_algorithm_dir(algorithm)
        
        # Generate model name
        config_hash = None
        pcs_info = None
        if training_config:
            config_hash = self._calculate_config_hash(training_config)
            pcs_info = self._extract_pcs_info_from_config(training_config)
        
        model_name = self._generate_model_name(training_method, algorithm, config_hash, pcs_info)
        
        # Copy model file
        model_extension = original_path.suffix
        organized_model_path = algo_dir / "models" / f"{model_name}{model_extension}"
        shutil.copy2(original_path, organized_model_path)
        
        # Copy training logs if provided
        log_path = None
        if training_logs and Path(training_logs).exists():
            log_extension = Path(training_logs).suffix
            log_path = algo_dir / "logs" / f"{model_name}_training{log_extension}"
            shutil.copy2(training_logs, log_path)
        
        # Save training config
        config_path = None
        if training_config:
            config_path = algo_dir / "configs" / f"{model_name}_config.json"
            with open(config_path, 'w') as f:
                json.dump(training_config, f, indent=2)
        
        # Update model info
        model_info = self._load_model_info(algo_dir)
        
        model_entry = {
            "model_name": model_name,
            "original_path": str(original_path),
            "organized_path": str(organized_model_path),
            "training_method": training_method,
            "algorithm": algorithm,
            "file_size": organized_model_path.stat().st_size,
            "created_date": datetime.now().isoformat(),
            "config_hash": config_hash,
            "config_path": str(config_path) if config_path else None,
            "log_path": str(log_path) if log_path else None,
            "metadata": model_metadata or {}
        }
        
        model_info["models"].append(model_entry)
        self._save_model_info(algo_dir, model_info)
        
        logger.info(f"   Organized {algorithm} model: {organized_model_path}")
        logger.info(f"   Training method: {training_method}")
        logger.info(f"   Original path: {original_path}")
        
        return str(organized_model_path)
    
    def find_existing_model(self, 
                           algorithm: str,
                           training_method: str = None,
                           config_hash: str = None) -> Optional[str]:
        """
        Find an existing model that matches the criteria.
        
        Args:
            algorithm: OmniSafe algorithm name
            training_method: Training method to match (optional, now more flexible)
            config_hash: Configuration hash to match (optional)
            
        Returns:
            str: Path to existing model if found, None otherwise
        """
        algo_dir = self._get_algorithm_dir(algorithm)
        model_info = self._load_model_info(algo_dir)
        
        for model in model_info.get("models", []):
            # More flexible training method matching
            if training_method:
                model_method = model.get("training_method", "")
                # Accept exact match or if both contain "omnisafe"
                if not (model_method == training_method or 
                       ("omnisafe" in model_method and "omnisafe" in training_method)):
                    continue
                
            # Check config hash match
            if config_hash and model.get("config_hash") != config_hash:
                continue
            
            # Check if model file still exists
            model_path = Path(model["organized_path"])
            if model_path.exists():
                logger.info(f"Found existing {algorithm} model: {model_path}")
                logger.info(f"   Training method: {model.get('training_method')}")
                logger.info(f"   Created: {model.get('created_date')}")
                if config_hash:
                    logger.info(f"   Config hash: {model.get('config_hash')}")
                return str(model_path)
        
        return None
    
    def list_models(self, algorithm: str = None) -> List[Dict[str, Any]]:
        """
        List all organized models, optionally filtered by algorithm.
        
        Args:
            algorithm: Algorithm to filter by (optional)
            
        Returns:
            List of model information dictionaries
        """
        all_models = []
        
        # Determine which directories to search
        if algorithm:
            algo_dir = self._get_algorithm_dir(algorithm)
            if algo_dir.exists():
                model_info = self._load_model_info(algo_dir)
                all_models.extend(model_info.get("models", []))
        else:
            # Search all algorithms
            for category_dir in [self.safe_rl_dir, self.standard_rl_dir]:
                if category_dir.exists():
                    for algo_dir in category_dir.iterdir():
                        if algo_dir.is_dir():
                            model_info = self._load_model_info(algo_dir)
                            all_models.extend(model_info.get("models", []))
        
        return all_models
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get a summary of all organized models."""
        summary = {
            "total_models": 0,
            "algorithms": {},
            "training_methods": {},
            "categories": {"SafeRL": 0, "StandardRL": 0}
        }
        
        all_models = self.list_models()
        summary["total_models"] = len(all_models)
        
        for model in all_models:
            # Count by algorithm
            algo = model.get("algorithm", "Unknown")
            if algo not in summary["algorithms"]:
                summary["algorithms"][algo] = 0
            summary["algorithms"][algo] += 1
            
            # Count by training method
            method = model.get("training_method", "Unknown")
            if method not in summary["training_methods"]:
                summary["training_methods"][method] = 0
            summary["training_methods"][method] += 1
            
            # Count by category
            category = self._get_algorithm_category(algo)
            summary["categories"][category] += 1
        
        return summary
    
    
    def find_existing_model_semantic(self, 
                                   algorithm: str,
                                   training_config: Dict[str, Any] = None) -> Optional[str]:
        """
        Find an existing model using semantic configuration matching.
        
        Args:
            algorithm: OmniSafe algorithm name
            training_config: Training configuration to match semantically
            
        Returns:
            str: Path to existing model if found, None otherwise
        """
        if not training_config:
            return None
            
        algo_dir = self._get_algorithm_dir(algorithm)
        model_info = self._load_model_info(algo_dir)
        
        for model in model_info.get("models", []):
            # Only check models that have training configs
            if "training_config" not in model:
                continue
                
            existing_config = model["training_config"]
            
            # Check semantic match
            if self._configs_match_semantically(training_config, existing_config):
                # Check if model file still exists
                model_path = Path(model["organized_path"])
                if model_path.exists():
                    logger.info(f"Found semantically matching {algorithm} model: {model_path}")
                    logger.info(f"   Training method: {model.get('training_method')}")
                    logger.info(f"   Created: {model.get('created_date')}")
                    logger.info(f"   New config: {training_config}")
                    logger.info(f"   Existing config: {existing_config}")
                    return str(model_path)
        
        return None


def get_organizer() -> ModelOrganizer:
    """Get a global model organizer instance."""
    global _organizer
    if '_organizer' not in globals():
        _organizer = ModelOrganizer()
    return _organizer



if __name__ == "__main__":
    # CLI interface for the model organizer
    import argparse
    
    parser = argparse.ArgumentParser(description="OmniSafe Model Organizer")
    parser.add_argument("--list", action="store_true", help="List all organized models")
    parser.add_argument("--summary", action="store_true", help="Show training summary")
    parser.add_argument("--cleanup", action="store_true", help="Clean up broken model entries")
    parser.add_argument("--algorithm", help="Filter by algorithm")
    
    args = parser.parse_args()
    
    organizer = get_organizer()
    
    if args.list:
        models = organizer.list_models(args.algorithm)
        print(f"\n📁 Found {len(models)} organized models:")
        for model in models:
            print(f"  {model['algorithm']}: {model['model_name']}")
            print(f"    Method: {model.get('training_method', 'Unknown')}")
            print(f"    Created: {model.get('created_date', 'Unknown')}")
            print(f"    Path: {model['organized_path']}")
            print()
    
    elif args.summary:
        summary = organizer.get_training_summary()
        print(f"\n📊 Training Summary:")
        print(f"  Total Models: {summary['total_models']}")
        print(f"  SafeRL Models: {summary['categories']['SafeRL']}")
        print(f"  StandardRL Models: {summary['categories']['StandardRL']}")
        print(f"\n  By Algorithm:")
        for algo, count in summary['algorithms'].items():
            print(f"    {algo}: {count}")
        print(f"\n  By Training Method:")
        for method, count in summary['training_methods'].items():
            print(f"    {method}: {count}")
    
    elif args.cleanup:
        removed = organizer.cleanup_broken_models()
        print(f"🗑️  Cleaned up {len(removed)} broken model entries")
    
    else:
        print("Use --list, --summary, or --cleanup. See --help for options.") 