"""
SAI platform submission workflow for Franka Golf RL.
"""

import os
import sys
import time
from typing import Dict, Any, Optional, Callable, Union
import numpy as np
from pathlib import Path

# SAI imports
try:
    from sai_rl import SAIClient
except ImportError as e:
    print(f"Warning: SAI import failed: {e}")
    SAIClient = None

# SB3 imports
from stable_baselines3 import SAC

# Local imports
from utils import (
    create_sai_compatible_action_function,
    prepare_model_for_submission,
    load_model_for_submission,
    test_action_function_with_environment
)
from config import ExperimentConfig, get_default_config
from env_wrapper import FrankaGolfWrapper


class SAISubmissionManager:
    """
    Manages the complete SAI submission workflow including:
    - Model preparation and validation
    - Benchmarking integration
    - Watch functionality for visual evaluation
    - Submission with proper error handling
    """
    
    def __init__(self, competition_id: str = "franka-ml-hiring"):
        """
        Initialize the submission manager.
        
        Args:
            competition_id: SAI competition ID
        """
        self.competition_id = competition_id
        self.sai_client: Optional[SAIClient] = None
        self.env = None
        self.model: Optional[SAC] = None
        self.action_function: Optional[Callable] = None
        
        # Submission tracking
        self.submission_history = []
        self.benchmark_results = []
        
    def initialize_sai_client(self) -> bool:
        """
        Initialize SAI client connection.
        
        Returns:
            True if successful, False otherwise
        """
        if SAIClient is None:
            print("✗ SAI client not available (import failed)")
            return False
        
        try:
            print(f"Initializing SAI client for competition: {self.competition_id}")
            self.sai_client = SAIClient(comp_id=self.competition_id)
            print("✓ SAI client initialized successfully")
            return True
        except Exception as e:
            print(f"✗ SAI client initialization failed: {e}")
            return False
    
    def create_environment(self) -> bool:
        """
        Create the Franka Golf environment.
        
        Returns:
            True if successful, False otherwise
        """
        if self.sai_client is None:
            print("✗ SAI client not initialized")
            return False
        
        try:
            print("Creating Franka Golf environment...")
            base_env = self.sai_client.make_env()
            
            # Wrap environment for compatibility
            self.env = FrankaGolfWrapper(base_env, normalize_obs=True)
            print("✓ Environment created and wrapped successfully")
            return True
        except Exception as e:
            print(f"✗ Environment creation failed: {e}")
            return False
    
    def load_trained_model(self, model_path: str, 
                          normalization_path: Optional[str] = None) -> bool:
        """
        Load a trained model and prepare action function.
        
        Args:
            model_path: Path to saved SB3 model
            normalization_path: Path to normalization parameters
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"Loading trained model from {model_path}")
            
            # Load model
            self.model = SAC.load(model_path)
            
            # Set environment for the model
            if self.env is not None:
                self.model.set_env(self.env)
            
            # Load normalization parameters if available
            normalize_obs = False
            obs_mean = None
            obs_std = None
            
            if normalization_path and os.path.exists(normalization_path):
                norm_data = np.load(normalization_path)
                obs_mean = norm_data['mean']
                obs_std = norm_data['std']
                normalize_obs = True
                print("✓ Normalization parameters loaded")
            elif hasattr(self.env, 'normalize_obs') and self.env.normalize_obs:
                # Get normalization stats from environment wrapper
                norm_stats = self.env.get_normalization_stats()
                obs_mean = norm_stats['mean']
                obs_std = norm_stats['std']
                normalize_obs = True
                print("✓ Using environment wrapper normalization stats")
            
            # Create action function
            self.action_function = create_sai_compatible_action_function(
                model=self.model,
                normalize_obs=normalize_obs,
                obs_mean=obs_mean,
                obs_std=obs_std
            )
            
            print("✓ Model loaded and action function created successfully")
            return True
            
        except Exception as e:
            print(f"✗ Model loading failed: {e}")
            return False
    
    def validate_submission_readiness(self) -> Dict[str, Any]:
        """
        Validate that all components are ready for submission.
        
        Returns:
            Dictionary containing validation results
        """
        print("Validating submission readiness...")
        
        validation_results = {
            'sai_client_ready': self.sai_client is not None,
            'environment_ready': self.env is not None,
            'model_ready': self.model is not None,
            'action_function_ready': self.action_function is not None,
            'overall_ready': False,
            'issues': []
        }
        
        # Check each component
        if not validation_results['sai_client_ready']:
            validation_results['issues'].append("SAI client not initialized")
        
        if not validation_results['environment_ready']:
            validation_results['issues'].append("Environment not created")
        
        if not validation_results['model_ready']:
            validation_results['issues'].append("Model not loaded")
        
        if not validation_results['action_function_ready']:
            validation_results['issues'].append("Action function not created")
        
        # Test action function if available
        if self.action_function is not None:
            try:
                from utils import test_action_function
                test_results = test_action_function(self.action_function, n_tests=10)
                validation_results['action_function_test'] = test_results
                
                if test_results['successful_tests'] < 10:
                    validation_results['issues'].append("Action function failed validation tests")
                else:
                    print("✓ Action function validation passed")
            except Exception as e:
                validation_results['issues'].append(f"Action function test failed: {e}")
        
        # Overall readiness
        validation_results['overall_ready'] = len(validation_results['issues']) == 0
        
        if validation_results['overall_ready']:
            print("✓ Submission validation passed - ready for submission")
        else:
            print("✗ Submission validation failed:")
            for issue in validation_results['issues']:
                print(f"  - {issue}")
        
        return validation_results
    
    def benchmark_model(self, n_episodes: int = 10, 
                       save_results: bool = True) -> Dict[str, Any]:
        """
        Run benchmarking using sai.benchmark().
        
        Args:
            n_episodes: Number of episodes for benchmarking
            save_results: Whether to save benchmark results
            
        Returns:
            Dictionary containing benchmark results
        """
        if not self.validate_submission_readiness()['overall_ready']:
            raise RuntimeError("Submission not ready for benchmarking")
        
        print(f"Running benchmark with {n_episodes} episodes...")
        
        try:
            # Run SAI benchmark
            benchmark_results = self.sai_client.benchmark(
                action_fn=self.action_function,
                n_episodes=n_episodes
            )
            
            # Process and enhance results
            processed_results = {
                'timestamp': time.time(),
                'n_episodes': n_episodes,
                'raw_results': benchmark_results,
                'success': True
            }
            
            # Extract key metrics if available
            if isinstance(benchmark_results, dict):
                processed_results.update({
                    'mean_reward': benchmark_results.get('mean_reward', 0.0),
                    'std_reward': benchmark_results.get('std_reward', 0.0),
                    'success_rate': benchmark_results.get('success_rate', 0.0),
                    'mean_episode_length': benchmark_results.get('mean_episode_length', 0.0)
                })
            
            # Save results
            if save_results:
                self.benchmark_results.append(processed_results)
            
            print("✓ Benchmark completed successfully")
            print(f"  Results: {processed_results}")
            
            return processed_results
            
        except Exception as e:
            print(f"✗ Benchmark failed: {e}")
            error_results = {
                'timestamp': time.time(),
                'n_episodes': n_episodes,
                'error': str(e),
                'success': False
            }
            
            if save_results:
                self.benchmark_results.append(error_results)
            
            return error_results
    
    def watch_model(self, n_episodes: int = 3, 
                   episode_length_limit: int = 650) -> Dict[str, Any]:
        """
        Watch model performance with visual evaluation using sai.watch().
        
        Args:
            n_episodes: Number of episodes to watch
            episode_length_limit: Maximum steps per episode
            
        Returns:
            Dictionary containing watch session results
        """
        if not self.validate_submission_readiness()['overall_ready']:
            raise RuntimeError("Submission not ready for watching")
        
        print(f"Starting watch session for {n_episodes} episodes...")
        print("Note: This will open a visual interface for model observation")
        
        try:
            # Run SAI watch
            watch_results = self.sai_client.watch(
                action_fn=self.action_function,
                n_episodes=n_episodes
            )
            
            # Process results
            processed_results = {
                'timestamp': time.time(),
                'n_episodes': n_episodes,
                'watch_completed': True,
                'raw_results': watch_results
            }
            
            print("✓ Watch session completed")
            return processed_results
            
        except Exception as e:
            print(f"✗ Watch session failed: {e}")
            return {
                'timestamp': time.time(),
                'n_episodes': n_episodes,
                'watch_completed': False,
                'error': str(e)
            }
    
    def submit_model(self, submission_name: Optional[str] = None,
                    validate_before_submit: bool = True) -> Dict[str, Any]:
        """
        Submit the model to SAI platform.
        
        Args:
            submission_name: Optional name for the submission
            validate_before_submit: Whether to validate before submitting
            
        Returns:
            Dictionary containing submission results
        """
        if validate_before_submit:
            validation = self.validate_submission_readiness()
            if not validation['overall_ready']:
                raise RuntimeError(f"Submission validation failed: {validation['issues']}")
        
        # Generate submission name if not provided
        if submission_name is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            submission_name = f"franka_golf_sac_{timestamp}"
        
        print(f"Submitting model as '{submission_name}'...")
        
        try:
            # Submit to SAI platform
            submission_results = self.sai_client.submit(
                action_fn=self.action_function,
                name=submission_name
            )
            
            # Process submission results
            processed_results = {
                'timestamp': time.time(),
                'submission_name': submission_name,
                'success': True,
                'raw_results': submission_results
            }
            
            # Extract submission ID if available
            if isinstance(submission_results, dict) and 'submission_id' in submission_results:
                processed_results['submission_id'] = submission_results['submission_id']
            
            # Save to submission history
            self.submission_history.append(processed_results)
            
            print("✓ Model submitted successfully")
            print(f"  Submission name: {submission_name}")
            if 'submission_id' in processed_results:
                print(f"  Submission ID: {processed_results['submission_id']}")
            
            return processed_results
            
        except Exception as e:
            print(f"✗ Model submission failed: {e}")
            error_results = {
                'timestamp': time.time(),
                'submission_name': submission_name,
                'success': False,
                'error': str(e)
            }
            
            self.submission_history.append(error_results)
            return error_results
    
    def get_submission_history(self) -> list:
        """Get the history of all submissions."""
        return self.submission_history.copy()
    
    def get_benchmark_history(self) -> list:
        """Get the history of all benchmark runs."""
        return self.benchmark_results.copy()
    
    def save_submission_report(self, filepath: str) -> None:
        """
        Save a comprehensive submission report.
        
        Args:
            filepath: Path to save the report
        """
        import json
        from datetime import datetime
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'competition_id': self.competition_id,
            'submission_history': self.submission_history,
            'benchmark_history': self.benchmark_results,
            'model_info': {
                'model_type': type(self.model).__name__ if self.model else None,
                'has_action_function': self.action_function is not None,
                'environment_ready': self.env is not None
            }
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✓ Submission report saved to {filepath}")


def create_submission_workflow(model_path: str,
                             normalization_path: Optional[str] = None,
                             competition_id: str = "franka-ml-hiring") -> SAISubmissionManager:
    """
    Create a complete submission workflow with a trained model.
    
    Args:
        model_path: Path to trained SB3 model
        normalization_path: Path to normalization parameters
        competition_id: SAI competition ID
        
    Returns:
        Configured SAISubmissionManager ready for submission
    """
    print("Creating SAI submission workflow...")
    
    # Initialize submission manager
    manager = SAISubmissionManager(competition_id)
    
    # Initialize SAI client
    if not manager.initialize_sai_client():
        raise RuntimeError("Failed to initialize SAI client")
    
    # Create environment
    if not manager.create_environment():
        raise RuntimeError("Failed to create environment")
    
    # Load trained model
    if not manager.load_trained_model(model_path, normalization_path):
        raise RuntimeError("Failed to load trained model")
    
    print("✓ Submission workflow created successfully")
    return manager


def quick_submission(model_path: str,
                    normalization_path: Optional[str] = None,
                    benchmark_episodes: int = 5,
                    submission_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Quick submission workflow that handles the complete process.
    
    Args:
        model_path: Path to trained model
        normalization_path: Path to normalization parameters
        benchmark_episodes: Number of episodes for benchmarking
        submission_name: Optional submission name
        
    Returns:
        Dictionary containing complete submission results
    """
    print("Starting quick submission workflow...")
    
    try:
        # Create submission workflow
        manager = create_submission_workflow(model_path, normalization_path)
        
        # Run benchmark
        print("Running benchmark before submission...")
        benchmark_results = manager.benchmark_model(n_episodes=benchmark_episodes)
        
        if not benchmark_results['success']:
            print("⚠ Benchmark failed, but proceeding with submission")
        
        # Submit model
        submission_results = manager.submit_model(submission_name)
        
        # Compile complete results
        complete_results = {
            'workflow_success': True,
            'benchmark_results': benchmark_results,
            'submission_results': submission_results,
            'submission_manager': manager
        }
        
        print("✓ Quick submission workflow completed successfully")
        return complete_results
        
    except Exception as e:
        print(f"✗ Quick submission workflow failed: {e}")
        return {
            'workflow_success': False,
            'error': str(e),
            'benchmark_results': None,
            'submission_results': None
        }


def main():
    """Main function for testing submission workflow."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SAI Submission Workflow")
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to trained SB3 model")
    parser.add_argument("--normalization-path", type=str, default=None,
                       help="Path to normalization parameters")
    parser.add_argument("--benchmark-only", action="store_true",
                       help="Only run benchmark, don't submit")
    parser.add_argument("--watch-only", action="store_true",
                       help="Only watch model, don't submit")
    parser.add_argument("--submission-name", type=str, default=None,
                       help="Name for the submission")
    parser.add_argument("--benchmark-episodes", type=int, default=5,
                       help="Number of episodes for benchmarking")
    parser.add_argument("--watch-episodes", type=int, default=3,
                       help="Number of episodes for watching")
    
    args = parser.parse_args()
    
    try:
        # Create submission workflow
        manager = create_submission_workflow(
            model_path=args.model_path,
            normalization_path=args.normalization_path
        )
        
        if args.watch_only:
            # Only watch the model
            watch_results = manager.watch_model(n_episodes=args.watch_episodes)
            print(f"Watch results: {watch_results}")
            
        elif args.benchmark_only:
            # Only run benchmark
            benchmark_results = manager.benchmark_model(n_episodes=args.benchmark_episodes)
            print(f"Benchmark results: {benchmark_results}")
            
        else:
            # Full submission workflow
            results = quick_submission(
                model_path=args.model_path,
                normalization_path=args.normalization_path,
                benchmark_episodes=args.benchmark_episodes,
                submission_name=args.submission_name
            )
            
            if results['workflow_success']:
                print("✓ Complete submission workflow successful")
            else:
                print(f"✗ Submission workflow failed: {results['error']}")
                sys.exit(1)
    
    except Exception as e:
        print(f"✗ Submission workflow error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()