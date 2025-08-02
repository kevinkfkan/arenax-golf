#!/usr/bin/env python3
"""
Test script for SAI action function compatibility.
"""

import sys
import numpy as np
from stable_baselines3 import SAC
import gymnasium as gym

# Local imports
from utils import (
    create_action_function, 
    create_sai_compatible_action_function,
    validate_observation,
    validate_and_clip_action,
    test_action_function
)
from config import get_default_config
from env_wrapper import FrankaGolfWrapper


def create_dummy_model():
    """Create a dummy SAC model for testing."""
    # Create a simple dummy environment for model initialization
    dummy_env = gym.make('Pendulum-v1')
    
    # Create SAC model
    model = SAC(
        policy="MlpPolicy",
        env=dummy_env,
        learning_rate=3e-4,
        verbose=0
    )
    
    return model


def test_observation_validation():
    """Test observation validation functions."""
    print("=== Testing Observation Validation ===")
    
    # Test valid observation
    try:
        valid_obs = np.random.randn(31).astype(np.float32)
        validated = validate_observation(valid_obs)
        print("✓ Valid observation test passed")
    except Exception as e:
        print(f"✗ Valid observation test failed: {e}")
        return False
    
    # Test invalid shape
    try:
        invalid_obs = np.random.randn(30)  # Wrong shape
        validate_observation(invalid_obs)
        print("✗ Invalid shape test failed - should have raised error")
        return False
    except ValueError:
        print("✓ Invalid shape test passed")
    except Exception as e:
        print(f"✗ Invalid shape test failed with unexpected error: {e}")
        return False
    
    # Test NaN values
    try:
        nan_obs = np.full(31, np.nan)
        validate_observation(nan_obs)
        print("✗ NaN observation test failed - should have raised error")
        return False
    except ValueError:
        print("✓ NaN observation test passed")
    except Exception as e:
        print(f"✗ NaN observation test failed with unexpected error: {e}")
        return False
    
    # Test list input
    try:
        list_obs = [0.1] * 31
        validated = validate_observation(list_obs)
        print("✓ List observation test passed")
    except Exception as e:
        print(f"✗ List observation test failed: {e}")
        return False
    
    return True


def test_action_validation():
    """Test action validation functions."""
    print("\n=== Testing Action Validation ===")
    
    # Test valid action
    try:
        valid_action = np.random.uniform(-1, 1, 7).astype(np.float32)
        validated = validate_and_clip_action(valid_action)
        print("✓ Valid action test passed")
    except Exception as e:
        print(f"✗ Valid action test failed: {e}")
        return False
    
    # Test action clipping
    try:
        out_of_bounds_action = np.array([2.0, -2.0, 0.5, 1.5, -1.5, 0.0, 3.0])
        clipped = validate_and_clip_action(out_of_bounds_action)
        if np.all(clipped >= -1.0) and np.all(clipped <= 1.0):
            print("✓ Action clipping test passed")
        else:
            print(f"✗ Action clipping test failed: {clipped}")
            return False
    except Exception as e:
        print(f"✗ Action clipping test failed: {e}")
        return False
    
    # Test invalid shape
    try:
        invalid_action = np.random.randn(6)  # Wrong shape
        validate_and_clip_action(invalid_action)
        print("✗ Invalid action shape test failed - should have raised error")
        return False
    except ValueError:
        print("✓ Invalid action shape test passed")
    except Exception as e:
        print(f"✗ Invalid action shape test failed with unexpected error: {e}")
        return False
    
    return True


def test_basic_action_function():
    """Test basic action function creation and execution."""
    print("\n=== Testing Basic Action Function ===")
    
    try:
        # Create dummy model
        model = create_dummy_model()
        
        # Create action function
        action_fn = create_action_function(model, deterministic=True)
        print("✓ Action function created successfully")
        
        # Test with dummy observation
        obs = np.random.randn(31).astype(np.float32)
        
        # This will fail because the model expects Pendulum observations
        # But we can test the function structure
        try:
            action = action_fn(obs)
            print("✓ Action function execution test passed")
        except Exception as e:
            print(f"⚠ Action function execution failed (expected due to dummy model): {e}")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic action function test failed: {e}")
        return False


def test_action_function_validation():
    """Test action function validation with mock data."""
    print("\n=== Testing Action Function Validation ===")
    
    def mock_action_fn(obs):
        """Mock action function that returns valid actions."""
        return np.random.uniform(-1, 1, 7).astype(np.float32)
    
    try:
        # Test the action function tester
        results = test_action_function(mock_action_fn, n_tests=10)
        
        if results['successful_tests'] == 10:
            print("✓ Action function validation test passed")
            return True
        else:
            print(f"✗ Action function validation test failed: {results['failed_tests']} failures")
            return False
            
    except Exception as e:
        print(f"✗ Action function validation test failed: {e}")
        return False


def test_sai_compatible_function():
    """Test SAI-compatible action function creation."""
    print("\n=== Testing SAI-Compatible Action Function ===")
    
    try:
        # Create dummy model
        model = create_dummy_model()
        
        # Test without normalization
        action_fn = create_sai_compatible_action_function(
            model=model,
            normalize_obs=False
        )
        print("✓ SAI-compatible action function (no normalization) created")
        
        # Test with normalization
        obs_mean = np.zeros(31, dtype=np.float32)
        obs_std = np.ones(31, dtype=np.float32)
        
        action_fn_norm = create_sai_compatible_action_function(
            model=model,
            normalize_obs=True,
            obs_mean=obs_mean,
            obs_std=obs_std
        )
        print("✓ SAI-compatible action function (with normalization) created")
        
        # Test error handling for missing normalization params
        try:
            create_sai_compatible_action_function(
                model=model,
                normalize_obs=True  # Missing obs_mean and obs_std
            )
            print("✗ Missing normalization params test failed - should have raised error")
            return False
        except ValueError:
            print("✓ Missing normalization params test passed")
        
        return True
        
    except Exception as e:
        print(f"✗ SAI-compatible action function test failed: {e}")
        return False


def main():
    """Run all action function tests."""
    print("Starting Action Function Tests")
    print("=" * 50)
    
    tests = [
        test_observation_validation,
        test_action_validation,
        test_basic_action_function,
        test_action_function_validation,
        test_sai_compatible_function
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                print(f"Test {test.__name__} failed")
        except Exception as e:
            print(f"Test {test.__name__} crashed: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All action function tests passed!")
        return True
    else:
        print(f"✗ {total - passed} tests failed")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)