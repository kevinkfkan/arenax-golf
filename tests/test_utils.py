"""
Unit tests for utility functions.
"""

import pytest
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch
import gymnasium as gym
from gymnasium import spaces

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    create_action_function,
    validate_observation,
    validate_and_clip_action,
    test_action_function,
    create_sai_compatible_action_function,
    prepare_model_for_submission,
    test_action_function_with_environment,
    load_model_for_submission,
    compute_task_metrics,
    log_training_progress,
    validate_action_bounds,
    setup_logging_directory
)


class MockSACModel:
    """Mock SAC model for testing."""
    
    def __init__(self):
        self.predict_calls = 0
        self.last_observation = None
        self.last_deterministic = None
    
    def predict(self, observation, deterministic=True):
        self.predict_calls += 1
        self.last_observation = observation
        self.last_deterministic = deterministic
        
        # Return valid action
        action = np.random.uniform(-1, 1, 7).astype(np.float32)
        return action, None
    
    def save(self, path):
        # Mock save functionality
        with open(f"{path}.zip", 'w') as f:
            f.write("mock_model_data")


class MockEnvironmentWrapper:
    """Mock environment wrapper for testing."""
    
    def __init__(self, normalize_obs=True):
        self.normalize_obs = normalize_obs
        self.reset_count = 0
        self.step_count = 0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32)
    
    def reset(self, **kwargs):
        self.reset_count += 1
        obs = np.random.randn(31).astype(np.float32)
        return obs, {}
    
    def step(self, action):
        self.step_count += 1
        obs = np.random.randn(31).astype(np.float32)
        reward = np.random.randn()
        terminated = self.step_count >= 50  # End after 50 steps
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info
    
    def get_normalization_stats(self):
        if self.normalize_obs:
            return {
                'mean': np.zeros(31, dtype=np.float32),
                'std': np.ones(31, dtype=np.float32),
                'count': 1000
            }
        else:
            return {
                'mean': np.zeros(31, dtype=np.float32),
                'std': np.ones(31, dtype=np.float32),
                'count': 0
            }


class TestObservationValidation:
    """Test observation validation functions."""
    
    def test_valid_observation(self):
        """Test validation of valid observations."""
        obs = np.random.randn(31).astype(np.float32)
        validated = validate_observation(obs)
        
        assert validated.shape == (31,)
        assert validated.dtype == np.float32
        np.testing.assert_array_equal(validated, obs)
    
    def test_list_observation(self):
        """Test validation of list observations."""
        obs_list = [0.1] * 31
        validated = validate_observation(obs_list)
        
        assert validated.shape == (31,)
        assert validated.dtype == np.float32
        assert np.allclose(validated, 0.1)
    
    def test_invalid_shape(self):
        """Test validation with invalid observation shape."""
        with pytest.raises(ValueError, match="Expected observation shape"):
            validate_observation(np.random.randn(30))
        
        with pytest.raises(ValueError, match="Expected observation shape"):
            validate_observation(np.random.randn(32))
    
    def test_nan_values(self):
        """Test validation with NaN values."""
        obs = np.full(31, np.nan)
        with pytest.raises(ValueError, match="contains NaN values"):
            validate_observation(obs)
    
    def test_infinite_values(self):
        """Test validation with infinite values."""
        obs = np.full(31, np.inf)
        with pytest.raises(ValueError, match="contains infinite values"):
            validate_observation(obs)
    
    def test_mixed_invalid_values(self):
        """Test validation with mixed invalid values."""
        obs = np.random.randn(31)
        obs[10] = np.nan
        obs[20] = np.inf
        
        with pytest.raises(ValueError, match="contains NaN values"):
            validate_observation(obs)


class TestActionValidation:
    """Test action validation functions."""
    
    def test_valid_action(self):
        """Test validation of valid actions."""
        action = np.random.uniform(-1, 1, 7).astype(np.float32)
        validated = validate_and_clip_action(action)
        
        assert validated.shape == (7,)
        assert validated.dtype == np.float32
        np.testing.assert_array_equal(validated, action)
    
    def test_action_clipping(self):
        """Test action clipping functionality."""
        action = np.array([2.0, -2.0, 0.5, 1.5, -1.5, 0.0, 3.0])
        expected = np.array([1.0, -1.0, 0.5, 1.0, -1.0, 0.0, 1.0])
        
        clipped = validate_and_clip_action(action)
        np.testing.assert_array_almost_equal(clipped, expected)
    
    def test_list_action(self):
        """Test validation of list actions."""
        action_list = [0.5, -0.3, 0.8, -0.1, 0.0, 0.9, -0.7]
        validated = validate_and_clip_action(action_list)
        
        assert validated.shape == (7,)
        assert validated.dtype == np.float32
        np.testing.assert_array_almost_equal(validated, action_list)
    
    def test_invalid_shape(self):
        """Test validation with invalid action shape."""
        with pytest.raises(ValueError, match="Expected action shape"):
            validate_and_clip_action(np.random.randn(6))
        
        with pytest.raises(ValueError, match="Expected action shape"):
            validate_and_clip_action(np.random.randn(8))
    
    def test_nan_values(self):
        """Test validation with NaN values."""
        action = np.full(7, np.nan)
        with pytest.raises(ValueError, match="contains NaN values"):
            validate_and_clip_action(action)
    
    def test_infinite_values(self):
        """Test validation with infinite values."""
        action = np.full(7, np.inf)
        with pytest.raises(ValueError, match="contains infinite values"):
            validate_and_clip_action(action)


class TestActionFunctionCreation:
    """Test action function creation."""
    
    def test_create_basic_action_function(self):
        """Test creation of basic action function."""
        model = MockSACModel()
        action_fn = create_action_function(model, deterministic=True)
        
        # Test function metadata
        assert action_fn.model_type == "MockSACModel"
        assert action_fn.deterministic is True
        assert action_fn.device == "cpu"
        
        # Test function execution
        obs = np.random.randn(31).astype(np.float32)
        action = action_fn(obs)
        
        assert action.shape == (7,)
        assert np.all(action >= -1.0) and np.all(action <= 1.0)
        assert model.predict_calls == 1
    
    def test_create_action_function_invalid_model(self):
        """Test creation with invalid model."""
        with pytest.raises(ValueError, match="Model cannot be None"):
            create_action_function(None)
        
        with pytest.raises(ValueError, match="must have a 'predict' method"):
            create_action_function(object())
    
    def test_create_sai_compatible_function_no_norm(self):
        """Test creation of SAI-compatible function without normalization."""
        model = MockSACModel()
        action_fn = create_sai_compatible_action_function(
            model=model,
            normalize_obs=False
        )
        
        # Test function metadata
        assert action_fn.normalize_obs is False
        assert action_fn.model_type == "MockSACModel"
        
        # Test function execution
        obs = np.random.randn(31).astype(np.float32)
        action = action_fn(obs)
        
        assert action.shape == (7,)
        assert np.all(action >= -1.0) and np.all(action <= 1.0)
    
    def test_create_sai_compatible_function_with_norm(self):
        """Test creation of SAI-compatible function with normalization."""
        model = MockSACModel()
        obs_mean = np.random.randn(31).astype(np.float32)
        obs_std = np.ones(31, dtype=np.float32)
        
        action_fn = create_sai_compatible_action_function(
            model=model,
            normalize_obs=True,
            obs_mean=obs_mean,
            obs_std=obs_std
        )
        
        # Test function metadata
        assert action_fn.normalize_obs is True
        
        # Test function execution
        obs = np.random.randn(31).astype(np.float32)
        action = action_fn(obs)
        
        assert action.shape == (7,)
        assert np.all(action >= -1.0) and np.all(action <= 1.0)
    
    def test_sai_compatible_function_missing_norm_params(self):
        """Test error when normalization parameters are missing."""
        model = MockSACModel()
        
        with pytest.raises(ValueError, match="normalization parameters required"):
            create_sai_compatible_action_function(
                model=model,
                normalize_obs=True
            )


class TestActionFunctionTesting:
    """Test action function testing utilities."""
    
    def test_action_function_testing(self):
        """Test action function testing with mock function."""
        def mock_action_fn(obs):
            return np.random.uniform(-1, 1, 7).astype(np.float32)
        
        results = test_action_function(mock_action_fn, n_tests=10)
        
        assert results['total_tests'] == 10
        assert results['successful_tests'] == 10
        assert results['failed_tests'] == 0
        assert len(results['errors']) == 0
        assert 'summary' in results
        assert results['summary']['success_rate'] == 1.0
    
    def test_action_function_testing_with_failures(self):
        """Test action function testing with failing function."""
        def failing_action_fn(obs):
            if np.random.random() < 0.3:  # 30% failure rate
                raise ValueError("Random failure")
            return np.random.uniform(-1, 1, 7).astype(np.float32)
        
        results = test_action_function(failing_action_fn, n_tests=10)
        
        assert results['total_tests'] == 10
        assert results['failed_tests'] > 0
        assert len(results['errors']) > 0
    
    def test_action_function_with_environment(self):
        """Test action function testing with environment."""
        def mock_action_fn(obs):
            return np.random.uniform(-1, 1, 7).astype(np.float32)
        
        env_wrapper = MockEnvironmentWrapper()
        results = test_action_function_with_environment(
            mock_action_fn, env_wrapper, n_episodes=3
        )
        
        assert results['episodes_completed'] == 3
        assert results['total_steps'] > 0
        assert len(results['episode_rewards']) == 3
        assert len(results['episode_lengths']) == 3
        assert results['action_errors'] == 0
        assert results['success'] is True


class TestModelPreparation:
    """Test model preparation for submission."""
    
    def test_prepare_model_for_submission(self):
        """Test model preparation workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model = MockSACModel()
            env_wrapper = MockEnvironmentWrapper(normalize_obs=True)
            save_path = os.path.join(temp_dir, "test_model")
            
            # Mock the test functions to avoid long execution
            with patch('utils.test_action_function') as mock_test_fn, \
                 patch('utils.test_action_function_with_environment') as mock_test_env:
                
                mock_test_fn.return_value = {
                    'successful_tests': 100,
                    'total_tests': 100,
                    'failed_tests': 0
                }
                
                mock_test_env.return_value = {
                    'episodes_completed': 5,
                    'success': True
                }
                
                submission_info = prepare_model_for_submission(
                    model=model,
                    env_wrapper=env_wrapper,
                    save_path=save_path,
                    test_episodes=5
                )
                
                assert submission_info['submission_ready'] is True
                assert submission_info['normalize_obs'] is True
                assert submission_info['model_type'] == "MockSACModel"
                assert os.path.exists(f"{save_path}.zip")
                assert os.path.exists(submission_info['normalization_path'])
    
    def test_prepare_model_without_normalization(self):
        """Test model preparation without normalization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model = MockSACModel()
            env_wrapper = MockEnvironmentWrapper(normalize_obs=False)
            save_path = os.path.join(temp_dir, "test_model")
            
            with patch('utils.test_action_function') as mock_test_fn, \
                 patch('utils.test_action_function_with_environment') as mock_test_env:
                
                mock_test_fn.return_value = {
                    'successful_tests': 100,
                    'total_tests': 100,
                    'failed_tests': 0
                }
                
                mock_test_env.return_value = {
                    'episodes_completed': 5,
                    'success': True
                }
                
                submission_info = prepare_model_for_submission(
                    model=model,
                    env_wrapper=env_wrapper,
                    save_path=save_path,
                    test_episodes=5
                )
                
                assert submission_info['submission_ready'] is True
                assert submission_info['normalize_obs'] is False
                assert submission_info['normalization_path'] is None


class TestUtilityFunctions:
    """Test various utility functions."""
    
    def test_compute_task_metrics(self):
        """Test task metrics computation."""
        info = {
            'ball_position': np.array([1.0, 2.0, 3.0]),
            'hole_position': np.array([0.0, 0.0, 0.0]),
            'club_position': np.array([0.5, 1.0, 1.5]),
            'end_effector_position': np.array([0.6, 1.1, 1.6])
        }
        
        metrics = compute_task_metrics(info)
        
        assert 'ball_distance_from_origin' in metrics
        assert 'ball_to_hole_distance' in metrics
        assert 'club_distance_from_origin' in metrics
        assert 'ee_to_club_distance' in metrics
        
        # Check calculations
        expected_ball_dist = np.linalg.norm([1.0, 2.0, 3.0])
        assert np.isclose(metrics['ball_distance_from_origin'], expected_ball_dist)
        
        expected_ball_to_hole = np.linalg.norm([1.0, 2.0, 3.0])
        assert np.isclose(metrics['ball_to_hole_distance'], expected_ball_to_hole)
    
    def test_compute_task_metrics_partial_info(self):
        """Test task metrics with partial information."""
        info = {
            'ball_position': np.array([1.0, 2.0, 3.0])
        }
        
        metrics = compute_task_metrics(info)
        
        assert 'ball_distance_from_origin' in metrics
        assert 'ball_to_hole_distance' not in metrics
        assert 'club_distance_from_origin' not in metrics
    
    def test_validate_action_bounds(self):
        """Test action bounds validation."""
        # Test with Box action space
        action_space = spaces.Box(low=-2.0, high=2.0, shape=(7,), dtype=np.float32)
        action = np.array([3.0, -3.0, 1.0, -1.0, 0.0, 2.5, -2.5])
        
        clipped = validate_action_bounds(action, action_space)
        expected = np.array([2.0, -2.0, 1.0, -1.0, 0.0, 2.0, -2.0])
        
        np.testing.assert_array_almost_equal(clipped, expected)
    
    def test_validate_action_bounds_default(self):
        """Test action bounds validation with default bounds."""
        # Test with action space without bounds
        action_space = Mock()
        delattr(action_space, 'low') if hasattr(action_space, 'low') else None
        delattr(action_space, 'high') if hasattr(action_space, 'high') else None
        
        action = np.array([2.0, -2.0, 0.5, 1.5, -1.5, 0.0, 3.0])
        clipped = validate_action_bounds(action, action_space)
        expected = np.array([1.0, -1.0, 0.5, 1.0, -1.0, 0.0, 1.0])
        
        np.testing.assert_array_almost_equal(clipped, expected)
    
    def test_setup_logging_directory(self):
        """Test logging directory setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = setup_logging_directory(temp_dir)
            
            assert os.path.exists(log_dir)
            assert os.path.basename(log_dir).startswith("franka_golf_")
            assert temp_dir in log_dir
    
    def test_log_training_progress(self):
        """Test training progress logging."""
        # This function just prints, so we test it doesn't crash
        log_training_progress(
            step=1000,
            episode_reward=15.5,
            episode_length=200,
            additional_metrics={'success_rate': 0.8, 'ball_distance': 2.3}
        )
        
        # Test without additional metrics
        log_training_progress(
            step=2000,
            episode_reward=20.1,
            episode_length=150
        )


class TestModelLoading:
    """Test model loading functionality."""
    
    def test_load_model_for_submission(self):
        """Test loading model for submission."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "test_model")
            
            # Create mock model file
            with open(f"{model_path}.zip", 'w') as f:
                f.write("mock_model_data")
            
            # Create normalization file
            norm_path = f"{model_path}_normalization.npz"
            np.savez(norm_path, 
                    mean=np.zeros(31, dtype=np.float32),
                    std=np.ones(31, dtype=np.float32))
            
            with patch('utils.SAC') as mock_sac_class:
                mock_model = MockSACModel()
                mock_sac_class.load.return_value = mock_model
                
                action_fn = load_model_for_submission(model_path, norm_path)
                
                # Test that action function works
                obs = np.random.randn(31).astype(np.float32)
                action = action_fn(obs)
                
                assert action.shape == (7,)
                assert np.all(action >= -1.0) and np.all(action <= 1.0)
    
    def test_load_model_without_normalization(self):
        """Test loading model without normalization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "test_model")
            
            # Create mock model file
            with open(f"{model_path}.zip", 'w') as f:
                f.write("mock_model_data")
            
            with patch('utils.SAC') as mock_sac_class:
                mock_model = MockSACModel()
                mock_sac_class.load.return_value = mock_model
                
                action_fn = load_model_for_submission(model_path)
                
                # Test that action function works
                obs = np.random.randn(31).astype(np.float32)
                action = action_fn(obs)
                
                assert action.shape == (7,)
                assert np.all(action >= -1.0) and np.all(action <= 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])