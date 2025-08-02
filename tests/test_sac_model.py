"""
Test script for SAC model initialization and configuration.
"""

import pytest
import numpy as np
import gymnasium as gym
from unittest.mock import Mock, MagicMock
import torch

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ExperimentConfig, SACConfig, TrainingConfig, EnvironmentConfig
from training import TrainingManager
from env_wrapper import FrankaGolfWrapper


class MockFrankaGolfEnv(gym.Env):
    """Mock Franka Golf environment for testing."""
    
    def __init__(self):
        super().__init__()
        # Define action and observation spaces as per Franka Golf specs
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32)
        self.reset_count = 0
        self.step_count = 0
    
    def reset(self, **kwargs):
        self.reset_count += 1
        obs = np.random.randn(31).astype(np.float32)
        return obs, {}
    
    def step(self, action):
        self.step_count += 1
        obs = np.random.randn(31).astype(np.float32)
        reward = np.random.randn()
        terminated = False
        truncated = self.step_count >= 650  # Max episode length
        info = {}
        return obs, reward, terminated, truncated, info


def test_sac_config_validation():
    """Test SAC configuration validation."""
    print("Testing SAC configuration validation...")
    
    # Test valid configuration
    config = SACConfig()
    config.validate()  # Should not raise
    print("✓ Default SAC configuration is valid")
    
    # Test invalid learning rate
    with pytest.raises(ValueError, match="learning_rate must be in"):
        invalid_config = SACConfig(learning_rate=0.0)
    
    with pytest.raises(ValueError, match="learning_rate must be in"):
        invalid_config = SACConfig(learning_rate=2.0)
    
    # Test invalid gamma
    with pytest.raises(ValueError, match="gamma must be in"):
        invalid_config = SACConfig(gamma=0.0)
    
    # Test invalid tau
    with pytest.raises(ValueError, match="tau must be in"):
        invalid_config = SACConfig(tau=0.0)
    
    # Test invalid entropy coefficient
    with pytest.raises(ValueError, match="ent_coef must be"):
        invalid_config = SACConfig(ent_coef="invalid")
    
    with pytest.raises(ValueError, match="ent_coef must be non-negative"):
        invalid_config = SACConfig(ent_coef=-1.0)
    
    # Test invalid batch size
    with pytest.raises(ValueError, match="batch_size must be positive"):
        invalid_config = SACConfig(batch_size=0)
    
    # Test invalid network architecture
    with pytest.raises(ValueError, match="net_arch cannot be empty"):
        invalid_config = SACConfig(net_arch=[])
    
    with pytest.raises(ValueError, match="All network architecture values must be positive"):
        invalid_config = SACConfig(net_arch=[256, 0, 128])
    
    print("✓ SAC configuration validation tests passed")


def test_experiment_config():
    """Test complete experiment configuration."""
    print("Testing experiment configuration...")
    
    # Test default configuration
    config = ExperimentConfig()
    config.validate()  # Should not raise
    print("✓ Default experiment configuration is valid")
    
    # Test configuration dictionary conversion
    config_dict = config.to_dict()
    assert 'learning_rate' in config_dict
    assert 'gamma' in config_dict
    assert 'net_arch' in config_dict
    print("✓ Configuration dictionary conversion works")
    
    # Test configuration from dictionary
    new_config = ExperimentConfig.from_dict({
        'sac': {'learning_rate': 1e-3, 'gamma': 0.95},
        'training': {'total_timesteps': 100000},
        'environment': {'competition_id': 'test-competition'}
    })
    assert new_config.sac.learning_rate == 1e-3
    assert new_config.sac.gamma == 0.95
    assert new_config.training.total_timesteps == 100000
    print("✓ Configuration from dictionary works")


def test_training_manager_initialization():
    """Test TrainingManager initialization."""
    print("Testing TrainingManager initialization...")
    
    # Create mock environment
    env = MockFrankaGolfEnv()
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    
    # Test with ExperimentConfig
    config = ExperimentConfig()
    manager = TrainingManager(wrapped_env, config)
    assert manager.experiment_config is not None
    assert isinstance(manager.config, dict)
    print("✓ TrainingManager initialization with ExperimentConfig works")
    
    # Test with dictionary config
    config_dict = config.to_dict()
    manager2 = TrainingManager(wrapped_env, config_dict)
    assert manager2.experiment_config is None
    assert isinstance(manager2.config, dict)
    print("✓ TrainingManager initialization with dictionary works")


def test_sac_model_creation():
    """Test SAC model creation and configuration."""
    print("Testing SAC model creation...")
    
    # Create mock environment
    env = MockFrankaGolfEnv()
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    
    # Create training manager
    config = ExperimentConfig()
    manager = TrainingManager(wrapped_env, config)
    
    # Create model
    model = manager.create_model()
    
    # Verify model properties
    assert model is not None
    assert hasattr(model, 'policy')
    assert hasattr(model, 'replay_buffer')
    assert model.learning_rate == config.sac.learning_rate
    assert model.gamma == config.sac.gamma
    assert model.tau == config.sac.tau
    assert model.batch_size == config.sac.batch_size
    
    print("✓ SAC model creation successful")
    print(f"  Model type: {type(model)}")
    print(f"  Learning rate: {model.learning_rate}")
    print(f"  Gamma: {model.gamma}")
    print(f"  Batch size: {model.batch_size}")


def test_model_forward_pass():
    """Test model forward pass and action generation."""
    print("Testing model forward pass...")
    
    # Create mock environment
    env = MockFrankaGolfEnv()
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    
    # Create training manager and model
    config = ExperimentConfig()
    manager = TrainingManager(wrapped_env, config)
    model = manager.create_model()
    
    # Test forward pass
    test_results = manager.test_model_initialization()
    
    # Verify test results
    assert test_results['model_created'] is True
    assert test_results['forward_pass_successful'] is True
    assert test_results['action_bounds_valid'] is True
    assert len(test_results['test_actions']) > 0
    assert len(test_results['test_observations']) > 0
    
    print("✓ Model forward pass tests successful")
    print(f"  Number of test actions: {len(test_results['test_actions'])}")
    print(f"  Number of test observations: {len(test_results['test_observations'])}")
    
    # Check action statistics
    for i, action_info in enumerate(test_results['test_actions'][:2]):  # Show first 2
        print(f"  Action {i}: min={action_info['action_min']:.3f}, "
              f"max={action_info['action_max']:.3f}, mean={action_info['action_mean']:.3f}")


def test_custom_hyperparameters():
    """Test SAC model with custom hyperparameters."""
    print("Testing custom hyperparameters...")
    
    # Create mock environment
    env = MockFrankaGolfEnv()
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    
    # Create custom configuration
    custom_sac_config = SACConfig(
        learning_rate=1e-3,
        gamma=0.95,
        tau=0.01,
        ent_coef=0.2,
        net_arch=[128, 128, 64],
        batch_size=128,
        buffer_size=500000,
        learning_starts=5000
    )
    
    custom_config = ExperimentConfig(sac=custom_sac_config)
    manager = TrainingManager(wrapped_env, custom_config)
    model = manager.create_model()
    
    # Verify custom parameters
    assert model.learning_rate == 1e-3
    assert model.gamma == 0.95
    assert model.tau == 0.01
    assert model.ent_coef == 0.2
    assert model.batch_size == 128
    assert model.replay_buffer.buffer_size == 500000
    assert model.learning_starts == 5000
    
    print("✓ Custom hyperparameters applied correctly")
    print(f"  Custom learning rate: {model.learning_rate}")
    print(f"  Custom gamma: {model.gamma}")
    print(f"  Custom batch size: {model.batch_size}")


def test_environment_validation():
    """Test environment validation in TrainingManager."""
    print("Testing environment validation...")
    
    # Test with valid environment
    env = MockFrankaGolfEnv()
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    config = ExperimentConfig()
    
    # Should not raise
    manager = TrainingManager(wrapped_env, config)
    print("✓ Valid environment passes validation")
    
    # Test with invalid action space
    class InvalidActionEnv(gym.Env):
        def __init__(self):
            self.action_space = gym.spaces.Discrete(5)  # Invalid for SAC
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32)
    
    invalid_env = InvalidActionEnv()
    with pytest.raises(ValueError, match="SAC requires continuous action space"):
        TrainingManager(invalid_env, config)
    
    print("✓ Invalid action space properly rejected")


if __name__ == "__main__":
    print("Running SAC model initialization tests...\n")
    
    try:
        test_sac_config_validation()
        print()
        
        test_experiment_config()
        print()
        
        test_training_manager_initialization()
        print()
        
        test_sac_model_creation()
        print()
        
        test_model_forward_pass()
        print()
        
        test_custom_hyperparameters()
        print()
        
        test_environment_validation()
        print()
        
        print("🎉 All SAC model initialization tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        raise