"""
Unit tests for the FrankaGolfWrapper environment wrapper.
"""

import unittest
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from unittest.mock import Mock, MagicMock
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_wrapper import FrankaGolfWrapper


class MockFrankaGolfEnv(gym.Env):
    """Mock environment for testing the wrapper."""
    
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32)
        self.reset_count = 0
        self.step_count = 0
    
    def reset(self, **kwargs):
        self.reset_count += 1
        obs = np.random.randn(31).astype(np.float32)
        info = {'success': False}
        return obs, info
    
    def step(self, action):
        self.step_count += 1
        obs = np.random.randn(31).astype(np.float32)
        reward = np.random.randn()
        terminated = False
        truncated = False
        info = {'success': False}
        return obs, reward, terminated, truncated, info
    
    def close(self):
        pass


class TestFrankaGolfWrapper(unittest.TestCase):
    """Test cases for FrankaGolfWrapper."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_env = MockFrankaGolfEnv()
        self.wrapper = FrankaGolfWrapper(self.mock_env, normalize_obs=True)
    
    def test_initialization(self):
        """Test wrapper initialization."""
        self.assertIsInstance(self.wrapper, gym.Wrapper)
        self.assertTrue(self.wrapper.normalize_obs)
        self.assertEqual(self.wrapper.current_episode_reward, 0)
        self.assertEqual(self.wrapper.current_episode_length, 0)
        self.assertEqual(len(self.wrapper.episode_rewards), 0)
    
    def test_space_validation(self):
        """Test that wrapper validates environment spaces correctly."""
        # Test with correct spaces - should not raise
        wrapper = FrankaGolfWrapper(self.mock_env)
        
        # Test with incorrect action space shape
        bad_env = MockFrankaGolfEnv()
        bad_env.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        
        with self.assertRaises(ValueError):
            FrankaGolfWrapper(bad_env)
        
        # Test with incorrect observation space shape
        bad_env2 = MockFrankaGolfEnv()
        bad_env2.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32)
        
        with self.assertRaises(ValueError):
            FrankaGolfWrapper(bad_env2)
    
    def test_action_validation_and_clipping(self):
        """Test action validation and clipping."""
        # Test normal action
        normal_action = np.array([0.5, -0.3, 0.8, -0.1, 0.0, 0.9, -0.7], dtype=np.float32)
        clipped_action = self.wrapper._validate_and_clip_action(normal_action)
        np.testing.assert_array_almost_equal(clipped_action, normal_action)
        
        # Test action that needs clipping
        extreme_action = np.array([1.5, -1.2, 0.8, -0.1, 0.0, 2.0, -1.8], dtype=np.float32)
        expected_clipped = np.array([1.0, -1.0, 0.8, -0.1, 0.0, 1.0, -1.0], dtype=np.float32)
        clipped_action = self.wrapper._validate_and_clip_action(extreme_action)
        np.testing.assert_array_almost_equal(clipped_action, expected_clipped)
        
        # Check that clipping was recorded
        self.assertGreater(self.wrapper.action_clipping_count, 0)
    
    def test_observation_normalization(self):
        """Test observation normalization functionality."""
        # Test with normalization enabled
        wrapper_norm = FrankaGolfWrapper(self.mock_env, normalize_obs=True)
        
        # First observation should initialize statistics
        obs1 = np.random.randn(31).astype(np.float32)
        normalized_obs1 = wrapper_norm._update_and_normalize_observation(obs1)
        self.assertEqual(wrapper_norm.obs_count, 1)
        
        # Second observation should use updated statistics
        obs2 = np.random.randn(31).astype(np.float32)
        normalized_obs2 = wrapper_norm._update_and_normalize_observation(obs2)
        self.assertEqual(wrapper_norm.obs_count, 2)
        
        # Test with normalization disabled
        wrapper_no_norm = FrankaGolfWrapper(self.mock_env, normalize_obs=False)
        obs3 = np.random.randn(31).astype(np.float32)
        result = wrapper_no_norm._update_and_normalize_observation(obs3)
        np.testing.assert_array_equal(result, obs3)
    
    def test_reset_functionality(self):
        """Test environment reset functionality."""
        # Do a few steps first
        obs, info = self.wrapper.reset()
        self.wrapper.step(np.random.randn(7))
        self.wrapper.step(np.random.randn(7))
        
        # Reset should update episode statistics
        initial_episodes = len(self.wrapper.episode_rewards)
        obs, info = self.wrapper.reset()
        
        self.assertEqual(len(self.wrapper.episode_rewards), initial_episodes + 1)
        self.assertEqual(self.wrapper.current_episode_reward, 0)
        self.assertEqual(self.wrapper.current_episode_length, 0)
        self.assertIsNotNone(self.wrapper.current_episode_start_time)
        self.assertEqual(obs.shape, (31,))
        self.assertEqual(obs.dtype, np.float32)
    
    def test_step_functionality(self):
        """Test environment step functionality."""
        obs, info = self.wrapper.reset()
        
        action = np.random.randn(7)
        obs, reward, terminated, truncated, info = self.wrapper.step(action)
        
        self.assertEqual(obs.shape, (31,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertIsInstance(reward, (int, float, np.number))
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)
        
        # Check episode tracking
        self.assertEqual(self.wrapper.current_episode_length, 1)
        self.assertNotEqual(self.wrapper.current_episode_reward, 0)
    
    def test_episode_statistics(self):
        """Test episode statistics collection."""
        # Initially should have empty statistics
        stats = self.wrapper.get_episode_statistics()
        self.assertEqual(stats['episodes_completed'], 0)
        
        # Run a short episode
        obs, info = self.wrapper.reset()
        for _ in range(5):
            action = np.random.randn(7)
            obs, reward, terminated, truncated, info = self.wrapper.step(action)
        
        # Reset to complete the episode
        obs, info = self.wrapper.reset()
        
        # Check statistics
        stats = self.wrapper.get_episode_statistics()
        self.assertEqual(stats['episodes_completed'], 1)
        self.assertGreater(stats['mean_episode_length'], 0)
        self.assertIn('mean_episode_reward', stats)
        self.assertIn('action_clipping_rate', stats)
    
    def test_task_metrics(self):
        """Test task-specific metrics collection."""
        # Run a short episode
        obs, info = self.wrapper.reset()
        for _ in range(3):
            action = np.random.randn(7)
            obs, reward, terminated, truncated, info = self.wrapper.step(action)
        
        # Get task metrics
        metrics = self.wrapper.get_task_metrics()
        self.assertIn('ball_to_hole_distances', metrics)
        self.assertIn('episode_termination_reasons', metrics)
        self.assertIn('success_rate', metrics)
        self.assertIn('total_episodes', metrics)
    
    def test_statistics_reset(self):
        """Test statistics reset functionality."""
        # Generate some statistics
        obs, info = self.wrapper.reset()
        self.wrapper.step(np.random.randn(7))
        obs, info = self.wrapper.reset()  # Complete episode
        
        # Verify statistics exist
        stats = self.wrapper.get_episode_statistics()
        self.assertGreater(stats['episodes_completed'], 0)
        
        # Reset statistics
        self.wrapper.reset_statistics()
        
        # Verify statistics are cleared
        stats = self.wrapper.get_episode_statistics()
        self.assertEqual(stats['episodes_completed'], 0)
        self.assertEqual(self.wrapper.action_clipping_count, 0)
        self.assertEqual(self.wrapper.total_actions, 0)
    
    def test_normalization_stats(self):
        """Test normalization statistics retrieval."""
        # Test with normalization enabled
        wrapper_norm = FrankaGolfWrapper(self.mock_env, normalize_obs=True)
        obs, info = wrapper_norm.reset()
        
        norm_stats = wrapper_norm.get_normalization_stats()
        self.assertIn('mean', norm_stats)
        self.assertIn('std', norm_stats)
        self.assertIn('count', norm_stats)
        self.assertGreater(norm_stats['count'], 0)
        
        # Test with normalization disabled
        wrapper_no_norm = FrankaGolfWrapper(self.mock_env, normalize_obs=False)
        norm_stats = wrapper_no_norm.get_normalization_stats()
        np.testing.assert_array_equal(norm_stats['mean'], np.zeros(31))
        np.testing.assert_array_equal(norm_stats['std'], np.ones(31))


if __name__ == '__main__':
    # Run the tests
    unittest.main(verbosity=2)