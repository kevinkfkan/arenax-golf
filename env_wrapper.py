"""
Environment wrapper for Franka Golf to ensure SB3 compatibility.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
import time

# IK helper removed - using pure competition rewards only


class FrankaGolfWrapper(gym.Wrapper):
    """
    Gymnasium-compatible wrapper for the Franka Golf environment.
    Provides observation normalization, action space validation, and episode monitoring.
    
    This wrapper ensures full compatibility with Stable Baselines3 by:
    - Normalizing observations for better learning stability
    - Validating and clipping actions to proper bounds
    - Collecting episode statistics for monitoring
    - Providing task-specific metrics for the Franka Golf environment
    """
    
    def __init__(self, env: gym.Env, normalize_obs: bool = True):
        """
        Initialize the wrapper.
        
        Args:
            env: The base Franka Golf environment
            normalize_obs: Whether to normalize observations using running statistics
        """
        super().__init__(env)
        self.normalize_obs = normalize_obs
        self.reward_shaping = False  # Always disabled - using pure competition rewards
        
        # Validate environment spaces
        self._validate_environment_spaces()
        
        # Episode tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_start_times = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.current_episode_start_time = None
        
        # Simple metrics tracking
        self.success_count = 0
        self.total_episodes = 0
        
        # Observation normalization parameters
        if self.normalize_obs:
            self.obs_mean = np.zeros(self.observation_space.shape, dtype=np.float32)
            self.obs_std = np.ones(self.observation_space.shape, dtype=np.float32)
            self.obs_count = 0
            self.obs_sum = np.zeros(self.observation_space.shape, dtype=np.float64)
            self.obs_sum_sq = np.zeros(self.observation_space.shape, dtype=np.float64)
        
        # Action validation
        self.action_clipping_count = 0
        self.total_actions = 0
    
    def _validate_environment_spaces(self):
        """Validate that the environment has the expected action and observation spaces."""
        # Check action space
        if not isinstance(self.action_space, spaces.Box):
            raise ValueError(f"Expected Box action space, got {type(self.action_space)}")
        
        if self.action_space.shape != (7,):
            raise ValueError(f"Expected action space shape (7,), got {self.action_space.shape}")
        
        if not (np.allclose(self.action_space.low, -1.0) and np.allclose(self.action_space.high, 1.0)):
            raise ValueError(f"Expected action bounds [-1, 1], got [{self.action_space.low}, {self.action_space.high}]")
        
        # Check observation space
        if not isinstance(self.observation_space, spaces.Box):
            raise ValueError(f"Expected Box observation space, got {type(self.observation_space)}")
        
        if self.observation_space.shape != (31,):
            raise ValueError(f"Expected observation space shape (31,), got {self.observation_space.shape}")
        
        print("✓ Environment spaces validated successfully")
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and update episode statistics."""
        # Record previous episode statistics
        if self.current_episode_length > 0:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.total_episodes += 1
        
        # Reset episode tracking
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.current_episode_start_time = time.time()
        
        # Reset environment
        obs, info = self.env.reset(**kwargs)
        
        # Process observation
        if self.normalize_obs:
            obs = self._update_and_normalize_observation(obs)
        
        # Ensure observation is float32 for SB3 compatibility
        obs = obs.astype(np.float32)
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step the environment with action validation and observation processing."""
        # Validate and clip action
        action = self._validate_and_clip_action(action)
        
        # Step the environment
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update episode tracking
        self.current_episode_reward += reward
        self.current_episode_length += 1
        
        # Track simple success metrics
        if terminated and info.get('success', False):
            self.success_count += 1
        
        # Process observation
        if self.normalize_obs:
            obs = self._update_and_normalize_observation(obs)
        
        # Ensure observation is float32 for SB3 compatibility
        obs = obs.astype(np.float32)
        
        # No reward shaping - use pure competition rewards only
        # This ensures the agent learns the actual golf task, not artificial rewards
        
        return obs, reward, terminated, truncated, info
    
    def _validate_and_clip_action(self, action: np.ndarray) -> np.ndarray:
        """Validate and clip actions to ensure they are within bounds."""
        self.total_actions += 1
        
        # Ensure action is numpy array
        if not isinstance(action, np.ndarray):
            action = np.array(action)
        
        # Check if action needs clipping
        if np.any(action < -1.0) or np.any(action > 1.0):
            self.action_clipping_count += 1
            action = np.clip(action, -1.0, 1.0)
        
        # Ensure correct dtype
        action = action.astype(np.float32)
        
        return action
    
    def _update_and_normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Update running statistics and normalize observations."""
        if not self.normalize_obs:
            return obs
        
        # Convert to float64 for numerical stability
        obs = obs.astype(np.float64)
        
        # Update running statistics using Welford's online algorithm
        self.obs_count += 1
        self.obs_sum += obs
        self.obs_sum_sq += obs * obs
        
        # Calculate running mean and std
        self.obs_mean = self.obs_sum / self.obs_count
        variance = (self.obs_sum_sq / self.obs_count) - (self.obs_mean * self.obs_mean)
        self.obs_std = np.sqrt(np.maximum(variance, 1e-8))
        
        # Normalize observation
        normalized_obs = (obs - self.obs_mean) / self.obs_std
        
        # Clip to reasonable range to prevent extreme values
        normalized_obs = np.clip(normalized_obs, -10.0, 10.0)
        
        return normalized_obs.astype(np.float32)
    
    # Complex task metrics removed - keeping it simple
    
    # All reward shaping methods removed - using pure competition rewards only
    

    
    def set_reward_shaping(self, enabled: bool):
        """Reward shaping is disabled - always uses pure competition rewards."""
        self.reward_shaping = False  # Always disabled
        print("✓ Using pure competition rewards - no artificial shaping")
    
    # Reward breakdown methods removed - using pure competition rewards only
    
    def get_episode_statistics(self) -> Dict[str, float]:
        """Get simple episode statistics."""
        if not self.episode_rewards:
            return {'episodes': 0, 'mean_reward': 0.0, 'mean_length': 0.0, 'success_rate': 0.0}
        
        return {
            'episodes': len(self.episode_rewards),
            'mean_reward': float(np.mean(self.episode_rewards)),
            'mean_length': float(np.mean(self.episode_lengths)),
            'success_rate': float(self.success_count / self.total_episodes) if self.total_episodes > 0 else 0.0
        }
    
    # Complex task metrics methods removed - keeping it simple
    
    def reset_statistics(self):
        """Reset all collected statistics."""
        self.episode_rewards.clear()
        self.episode_lengths.clear()
        self.action_clipping_count = 0
        self.total_actions = 0
        self.success_count = 0
        self.total_episodes = 0
    
    def get_normalization_stats(self) -> Dict[str, np.ndarray]:
        """Get current observation normalization statistics."""
        if not self.normalize_obs:
            return {'mean': np.zeros(self.observation_space.shape), 'std': np.ones(self.observation_space.shape)}
        
        return {
            'mean': self.obs_mean.copy(),
            'std': self.obs_std.copy(),
            'count': self.obs_count
        }
    
    # All reward breakdown methods removed - using pure competition rewards only
    
    # IK debug methods removed - keeping it simple