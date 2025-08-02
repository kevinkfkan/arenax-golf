"""
Utility functions for Franka Golf RL training.
"""

import os
import numpy as np
from typing import Dict, Any, Callable, Optional, Union
import torch
import torch.nn as nn
from stable_baselines3 import SAC


def create_action_function(model: SAC, device: str = "cpu", deterministic: bool = True) -> Callable:
    """
    Create an action function for SAI submission compatibility.
    
    This function creates a wrapper around the SB3 model that ensures:
    - Proper observation preprocessing and validation
    - Action scaling and bounds checking
    - Compatibility with SAI platform requirements
    - Error handling for edge cases
    
    Args:
        model: Trained SB3 SAC model
        device: Device to run inference on ("cpu" or "cuda")
        deterministic: Whether to use deterministic actions (recommended for submission)
        
    Returns:
        Action function compatible with SAI platform
        
    Raises:
        ValueError: If model is None or invalid
        RuntimeError: If action function fails during execution
    """
    if model is None:
        raise ValueError("Model cannot be None")
    
    if not hasattr(model, 'predict'):
        raise ValueError("Model must have a 'predict' method (SB3 model expected)")
    
    # Validate device
    if device not in ["cpu", "cuda"]:
        device = "cpu"
    
    def action_fn(observation: np.ndarray) -> np.ndarray:
        """
        Action function for SAI submission.
        
        Args:
            observation: Environment observation (shape: (31,))
            
        Returns:
            Action array (shape: (7,)) with values in [-1, 1]
            
        Raises:
            RuntimeError: If action prediction fails
        """
        try:
            # Validate and preprocess observation
            obs = validate_observation(observation)
            
            # Get action from model
            action, _ = model.predict(obs, deterministic=deterministic)
            
            # Validate and clip action
            action = validate_and_clip_action(action)
            
            return action
            
        except Exception as e:
            raise RuntimeError(f"Action function failed: {e}")
    
    # Add metadata to the function for debugging
    action_fn.model_type = type(model).__name__
    action_fn.deterministic = deterministic
    action_fn.device = device
    
    return action_fn


def validate_observation(observation: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Validate and preprocess observation for model input.
    
    Args:
        observation: Raw observation from environment
        
    Returns:
        Validated observation array
        
    Raises:
        ValueError: If observation is invalid
    """
    # Convert to numpy array
    if not isinstance(observation, np.ndarray):
        try:
            obs = np.array(observation, dtype=np.float32)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Cannot convert observation to numpy array: {e}")
    else:
        obs = observation.astype(np.float32)
    
    # Validate shape
    if obs.shape != (31,):
        raise ValueError(f"Expected observation shape (31,), got {obs.shape}")
    
    # Check for invalid values
    if np.any(np.isnan(obs)):
        raise ValueError("Observation contains NaN values")
    
    if np.any(np.isinf(obs)):
        raise ValueError("Observation contains infinite values")
    
    return obs


def validate_and_clip_action(action: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Validate and clip action to ensure SAI platform compatibility.
    
    Args:
        action: Raw action from model
        
    Returns:
        Validated and clipped action array
        
    Raises:
        ValueError: If action is invalid
    """
    # Convert to numpy array
    if not isinstance(action, np.ndarray):
        try:
            action = np.array(action, dtype=np.float32)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Cannot convert action to numpy array: {e}")
    else:
        action = action.astype(np.float32)
    
    # Validate shape
    if action.shape != (7,):
        raise ValueError(f"Expected action shape (7,), got {action.shape}")
    
    # Check for invalid values
    if np.any(np.isnan(action)):
        raise ValueError("Action contains NaN values")
    
    if np.any(np.isinf(action)):
        raise ValueError("Action contains infinite values")
    
    # Clip to valid range [-1, 1]
    action = np.clip(action, -1.0, 1.0)
    
    return action


def test_action_function(action_fn: Callable, n_tests: int = 100) -> Dict[str, Any]:
    """
    Test action function with various inputs to ensure robustness.
    
    Args:
        action_fn: Action function to test
        n_tests: Number of random tests to perform
        
    Returns:
        Dictionary containing test results and statistics
    """
    test_results = {
        'total_tests': n_tests,
        'successful_tests': 0,
        'failed_tests': 0,
        'errors': [],
        'action_statistics': {
            'min_values': [],
            'max_values': [],
            'mean_values': [],
            'std_values': []
        }
    }
    
    print(f"Testing action function with {n_tests} random observations...")
    
    for i in range(n_tests):
        try:
            # Generate random observation
            obs = np.random.randn(31).astype(np.float32)
            
            # Test action function
            action = action_fn(obs)
            
            # Validate output
            if not isinstance(action, np.ndarray):
                raise ValueError(f"Action function returned {type(action)}, expected np.ndarray")
            
            if action.shape != (7,):
                raise ValueError(f"Action shape {action.shape}, expected (7,)")
            
            if not np.all(action >= -1.0) or not np.all(action <= 1.0):
                raise ValueError(f"Action values outside [-1, 1]: {action}")
            
            # Record statistics
            test_results['action_statistics']['min_values'].append(float(np.min(action)))
            test_results['action_statistics']['max_values'].append(float(np.max(action)))
            test_results['action_statistics']['mean_values'].append(float(np.mean(action)))
            test_results['action_statistics']['std_values'].append(float(np.std(action)))
            
            test_results['successful_tests'] += 1
            
        except Exception as e:
            test_results['failed_tests'] += 1
            test_results['errors'].append(f"Test {i}: {str(e)}")
            
            # Stop if too many failures
            if test_results['failed_tests'] > n_tests * 0.1:  # More than 10% failure rate
                print(f"Stopping tests due to high failure rate")
                break
    
    # Calculate summary statistics
    if test_results['action_statistics']['min_values']:
        stats = test_results['action_statistics']
        test_results['summary'] = {
            'success_rate': test_results['successful_tests'] / test_results['total_tests'],
            'action_range': [
                float(np.min(stats['min_values'])),
                float(np.max(stats['max_values']))
            ],
            'mean_action_magnitude': float(np.mean([abs(x) for x in stats['mean_values']])),
            'action_diversity': float(np.mean(stats['std_values']))
        }
    
    print(f"✓ Action function testing completed:")
    print(f"  Success rate: {test_results['successful_tests']}/{test_results['total_tests']}")
    if test_results['errors']:
        print(f"  Errors encountered: {len(test_results['errors'])}")
        for error in test_results['errors'][:3]:  # Show first 3 errors
            print(f"    {error}")
    
    return test_results


def create_sai_compatible_action_function(model: SAC, 
                                        normalize_obs: bool = True,
                                        obs_mean: Optional[np.ndarray] = None,
                                        obs_std: Optional[np.ndarray] = None) -> Callable:
    """
    Create SAI-compatible action function with observation normalization support.
    
    This function creates an action function that matches the exact requirements
    for SAI platform submission, including proper observation preprocessing
    if the model was trained with normalized observations.
    
    Args:
        model: Trained SB3 SAC model
        normalize_obs: Whether observations need normalization
        obs_mean: Observation mean for normalization (if normalize_obs=True)
        obs_std: Observation std for normalization (if normalize_obs=True)
        
    Returns:
        SAI-compatible action function
        
    Raises:
        ValueError: If normalization parameters are missing when needed
    """
    if normalize_obs and (obs_mean is None or obs_std is None):
        raise ValueError("Observation normalization parameters required when normalize_obs=True")
    
    if normalize_obs:
        obs_mean = obs_mean.astype(np.float32)
        obs_std = obs_std.astype(np.float32)
    
    def sai_action_fn(observation: np.ndarray) -> np.ndarray:
        """
        SAI-compatible action function with proper preprocessing.
        
        Args:
            observation: Raw environment observation
            
        Returns:
            Action array for environment
        """
        # Validate observation
        obs = validate_observation(observation)
        
        # Apply normalization if needed
        if normalize_obs:
            obs = (obs - obs_mean) / obs_std
            obs = np.clip(obs, -10.0, 10.0)  # Prevent extreme values
        
        # Get action from model (deterministic for submission)
        action, _ = model.predict(obs, deterministic=True)
        
        # Validate and return action
        return validate_and_clip_action(action)
    
    # Add metadata
    sai_action_fn.normalize_obs = normalize_obs
    sai_action_fn.model_type = type(model).__name__
    
    return sai_action_fn


def prepare_model_for_submission(model: SAC, 
                               env_wrapper,
                               save_path: str,
                               test_episodes: int = 5) -> Dict[str, Any]:
    """
    Prepare trained model for SAI submission with validation.
    
    Args:
        model: Trained SB3 SAC model
        env_wrapper: Environment wrapper with normalization stats
        save_path: Path to save the prepared model
        test_episodes: Number of episodes to test the action function
        
    Returns:
        Dictionary containing submission preparation results
    """
    print("Preparing model for SAI submission...")
    
    # Get normalization statistics if available
    normalize_obs = False
    obs_mean = None
    obs_std = None
    
    if hasattr(env_wrapper, 'normalize_obs') and env_wrapper.normalize_obs:
        normalize_obs = True
        norm_stats = env_wrapper.get_normalization_stats()
        obs_mean = norm_stats['mean']
        obs_std = norm_stats['std']
        print(f"✓ Using observation normalization (count: {norm_stats['count']})")
    
    # Create SAI-compatible action function
    try:
        action_fn = create_sai_compatible_action_function(
            model=model,
            normalize_obs=normalize_obs,
            obs_mean=obs_mean,
            obs_std=obs_std
        )
        print("✓ SAI-compatible action function created")
    except Exception as e:
        raise RuntimeError(f"Failed to create action function: {e}")
    
    # Test action function
    print("Testing action function...")
    test_results = test_action_function(action_fn, n_tests=100)
    
    if test_results['successful_tests'] < test_results['total_tests'] * 0.95:
        raise RuntimeError(f"Action function test failure rate too high: {test_results['failed_tests']}/{test_results['total_tests']}")
    
    # Test with actual environment episodes
    print(f"Testing action function with {test_episodes} environment episodes...")
    episode_test_results = test_action_function_with_environment(
        action_fn, env_wrapper, n_episodes=test_episodes
    )
    
    # Save model
    model.save(save_path)
    print(f"✓ Model saved to {save_path}")
    
    # Save normalization parameters if used
    if normalize_obs:
        norm_save_path = save_path + "_normalization.npz"
        np.savez(norm_save_path, mean=obs_mean, std=obs_std)
        print(f"✓ Normalization parameters saved to {norm_save_path}")
    
    # Prepare submission info
    submission_info = {
        'model_path': save_path,
        'normalize_obs': normalize_obs,
        'normalization_path': norm_save_path if normalize_obs else None,
        'action_function_tests': test_results,
        'environment_tests': episode_test_results,
        'model_type': type(model).__name__,
        'submission_ready': True
    }
    
    print("✓ Model preparation for submission completed")
    return submission_info


def test_action_function_with_environment(action_fn: Callable, 
                                        env_wrapper,
                                        n_episodes: int = 5) -> Dict[str, Any]:
    """
    Test action function with actual environment episodes.
    
    Args:
        action_fn: Action function to test
        env_wrapper: Environment wrapper
        n_episodes: Number of episodes to test
        
    Returns:
        Dictionary containing test results
    """
    test_results = {
        'episodes_completed': 0,
        'total_steps': 0,
        'episode_rewards': [],
        'episode_lengths': [],
        'action_errors': 0,
        'success': True
    }
    
    for episode in range(n_episodes):
        try:
            obs, _ = env_wrapper.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                try:
                    action = action_fn(obs)
                    obs, reward, terminated, truncated, info = env_wrapper.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                    episode_length += 1
                    test_results['total_steps'] += 1
                    
                except Exception as e:
                    test_results['action_errors'] += 1
                    print(f"Action error in episode {episode}, step {episode_length}: {e}")
                    break
            
            test_results['episodes_completed'] += 1
            test_results['episode_rewards'].append(episode_reward)
            test_results['episode_lengths'].append(episode_length)
            
            print(f"  Episode {episode + 1}: reward={episode_reward:.2f}, length={episode_length}")
            
        except Exception as e:
            print(f"Episode {episode} failed: {e}")
            test_results['success'] = False
    
    # Calculate summary statistics
    if test_results['episode_rewards']:
        test_results['mean_reward'] = float(np.mean(test_results['episode_rewards']))
        test_results['mean_length'] = float(np.mean(test_results['episode_lengths']))
    
    return test_results


def load_model_for_submission(model_path: str, 
                            normalization_path: Optional[str] = None) -> Callable:
    """
    Load a saved model and create action function for submission.
    
    Args:
        model_path: Path to saved SB3 model
        normalization_path: Path to normalization parameters (optional)
        
    Returns:
        SAI-compatible action function
    """
    print(f"Loading model from {model_path}")
    
    # Load model (environment will be set later)
    model = SAC.load(model_path)
    print("✓ Model loaded successfully")
    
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
    
    # Create action function
    action_fn = create_sai_compatible_action_function(
        model=model,
        normalize_obs=normalize_obs,
        obs_mean=obs_mean,
        obs_std=obs_std
    )
    
    print("✓ Action function created for submission")
    return action_fn


def compute_task_metrics(info: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute task-specific metrics from environment info.
    
    Args:
        info: Environment info dictionary
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    
    # Extract relevant information if available
    if 'ball_position' in info:
        ball_pos = info['ball_position']
        metrics['ball_distance_from_origin'] = np.linalg.norm(ball_pos)
    
    if 'hole_position' in info and 'ball_position' in info:
        hole_pos = info['hole_position']
        ball_pos = info['ball_position']
        metrics['ball_to_hole_distance'] = np.linalg.norm(ball_pos - hole_pos)
    
    if 'club_position' in info:
        club_pos = info['club_position']
        metrics['club_distance_from_origin'] = np.linalg.norm(club_pos)
    
    if 'end_effector_position' in info and 'club_position' in info:
        ee_pos = info['end_effector_position']
        club_pos = info['club_position']
        metrics['ee_to_club_distance'] = np.linalg.norm(ee_pos - club_pos)
    
    return metrics


def log_training_progress(step: int, episode_reward: float, episode_length: int, 
                         additional_metrics: Optional[Dict[str, float]] = None) -> None:
    """
    Log training progress information.
    
    Args:
        step: Current training step
        episode_reward: Episode reward
        episode_length: Episode length
        additional_metrics: Additional metrics to log
    """
    log_msg = f"Step: {step:6d} | Reward: {episode_reward:8.3f} | Length: {episode_length:3d}"
    
    if additional_metrics:
        for key, value in additional_metrics.items():
            log_msg += f" | {key}: {value:.3f}"
    
    print(log_msg)


def validate_action_bounds(action: np.ndarray, action_space) -> np.ndarray:
    """
    Validate and clip actions to be within the action space bounds.
    
    Args:
        action: Action array
        action_space: Gymnasium action space
        
    Returns:
        Clipped action array
    """
    if hasattr(action_space, 'low') and hasattr(action_space, 'high'):
        return np.clip(action, action_space.low, action_space.high)
    else:
        # Default to [-1, 1] for Franka Golf
        return np.clip(action, -1.0, 1.0)


def setup_logging_directory(log_dir: str) -> str:
    """
    Set up logging directory for training.
    
    Args:
        log_dir: Base logging directory
        
    Returns:
        Full path to created logging directory
    """
    import os
    from datetime import datetime
    
    # Create timestamped directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_log_dir = os.path.join(log_dir, f"franka_golf_{timestamp}")
    
    os.makedirs(full_log_dir, exist_ok=True)
    
    return full_log_dir