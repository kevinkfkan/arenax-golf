#!/usr/bin/env python3
"""
Test script for SAI submission workflow.
"""

import sys
import os
import tempfile
import numpy as np
from unittest.mock import Mock, patch

# Local imports
from submission import SAISubmissionManager, create_submission_workflow
from utils import create_sai_compatible_action_function


def create_mock_sai_client():
    """Create a mock SAI client for testing."""
    import gymnasium as gym
    from gymnasium import spaces
    
    mock_client = Mock()
    
    # Create a proper mock environment that inherits from gym.Env
    class MockFrankaEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.action_space = spaces.Box(
                low=np.full(7, -1.0, dtype=np.float32),
                high=np.full(7, 1.0, dtype=np.float32),
                shape=(7,),
                dtype=np.float32
            )
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(31,),
                dtype=np.float32
            )
        
        def reset(self, **kwargs):
            return np.random.randn(31).astype(np.float32), {}
        
        def step(self, action):
            return (
                np.random.randn(31).astype(np.float32),  # obs
                0.1,  # reward
                False,  # terminated
                False,  # truncated
                {}  # info
            )
        
        def render(self):
            pass
        
        def close(self):
            pass
    
    mock_client.make_env.return_value = MockFrankaEnv()
    
    # Mock benchmark
    mock_client.benchmark.return_value = {
        'mean_reward': 10.5,
        'std_reward': 2.3,
        'success_rate': 0.8,
        'mean_episode_length': 150.0
    }
    
    # Mock watch
    mock_client.watch.return_value = {
        'episodes_watched': 3,
        'visual_session_completed': True
    }
    
    # Mock submit
    mock_client.submit.return_value = {
        'submission_id': 'test_submission_123',
        'status': 'submitted',
        'timestamp': '2024-01-01T12:00:00Z'
    }
    
    return mock_client


def test_submission_manager_initialization():
    """Test SAISubmissionManager initialization."""
    print("=== Testing Submission Manager Initialization ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        if manager.competition_id == "test-competition":
            print("✓ Submission manager initialized correctly")
            return True
        else:
            print("✗ Competition ID not set correctly")
            return False
            
    except Exception as e:
        print(f"✗ Submission manager initialization failed: {e}")
        return False


def test_mock_sai_client_initialization():
    """Test SAI client initialization with mocking."""
    print("\n=== Testing Mock SAI Client Initialization ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        # Mock the SAI client
        with patch('submission.SAIClient') as mock_sai_class:
            mock_sai_class.return_value = create_mock_sai_client()
            
            success = manager.initialize_sai_client()
            
            if success and manager.sai_client is not None:
                print("✓ Mock SAI client initialization successful")
                return True
            else:
                print("✗ Mock SAI client initialization failed")
                return False
                
    except Exception as e:
        print(f"✗ Mock SAI client test failed: {e}")
        return False


def test_environment_creation():
    """Test environment creation with mocking."""
    print("\n=== Testing Environment Creation ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        # Mock the SAI client
        with patch('submission.SAIClient') as mock_sai_class:
            mock_sai_class.return_value = create_mock_sai_client()
            
            # Initialize client
            manager.initialize_sai_client()
            
            # Create environment
            success = manager.create_environment()
            
            if success and manager.env is not None:
                print("✓ Environment creation successful")
                return True
            else:
                print("✗ Environment creation failed")
                return False
                
    except Exception as e:
        print(f"✗ Environment creation test failed: {e}")
        return False


def test_model_loading():
    """Test model loading with a temporary model file."""
    print("\n=== Testing Model Loading ===")
    
    try:
        # Create a temporary model file (we'll mock the actual loading)
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            model_path = tmp_file.name
        
        try:
            manager = SAISubmissionManager("test-competition")
            
            # Mock SAI client and environment setup
            with patch('submission.SAIClient') as mock_sai_class:
                mock_sai_class.return_value = create_mock_sai_client()
                manager.initialize_sai_client()
                manager.create_environment()
                
                # Mock SAC.load
                with patch('submission.SAC') as mock_sac_class:
                    mock_model = Mock()
                    mock_model.predict.return_value = (np.random.uniform(-1, 1, 7), None)
                    mock_sac_class.load.return_value = mock_model
                    
                    success = manager.load_trained_model(model_path)
                    
                    if success and manager.model is not None and manager.action_function is not None:
                        print("✓ Model loading successful")
                        return True
                    else:
                        print("✗ Model loading failed")
                        return False
        
        finally:
            # Clean up temporary file
            if os.path.exists(model_path):
                os.unlink(model_path)
                
    except Exception as e:
        print(f"✗ Model loading test failed: {e}")
        return False


def test_validation():
    """Test submission readiness validation."""
    print("\n=== Testing Submission Validation ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        # Test validation with empty manager
        validation = manager.validate_submission_readiness()
        
        if not validation['overall_ready'] and len(validation['issues']) > 0:
            print("✓ Empty manager validation correctly failed")
        else:
            print("✗ Empty manager validation should have failed")
            return False
        
        # Test validation with fully setup manager
        with patch('submission.SAIClient') as mock_sai_class, \
             patch('submission.SAC') as mock_sac_class:
            
            mock_sai_class.return_value = create_mock_sai_client()
            mock_model = Mock()
            mock_model.predict.return_value = (np.random.uniform(-1, 1, 7), None)
            mock_sac_class.load.return_value = mock_model
            
            # Setup manager
            manager.initialize_sai_client()
            manager.create_environment()
            
            # Create a temporary model file
            with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
                model_path = tmp_file.name
            
            try:
                manager.load_trained_model(model_path)
                
                # Test validation with full setup
                validation = manager.validate_submission_readiness()
                
                if validation['overall_ready']:
                    print("✓ Full manager validation successful")
                    return True
                else:
                    print(f"✗ Full manager validation failed: {validation['issues']}")
                    return False
            
            finally:
                if os.path.exists(model_path):
                    os.unlink(model_path)
                
    except Exception as e:
        print(f"✗ Validation test failed: {e}")
        return False


def test_benchmark_workflow():
    """Test benchmarking workflow."""
    print("\n=== Testing Benchmark Workflow ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        with patch('submission.SAIClient') as mock_sai_class, \
             patch('submission.SAC') as mock_sac_class:
            
            mock_sai_class.return_value = create_mock_sai_client()
            mock_model = Mock()
            mock_model.predict.return_value = (np.random.uniform(-1, 1, 7), None)
            mock_sac_class.load.return_value = mock_model
            
            # Setup manager
            manager.initialize_sai_client()
            manager.create_environment()
            
            with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
                model_path = tmp_file.name
            
            try:
                manager.load_trained_model(model_path)
                
                # Run benchmark
                results = manager.benchmark_model(n_episodes=3)
                
                if results['success'] and 'mean_reward' in results:
                    print("✓ Benchmark workflow successful")
                    return True
                else:
                    print(f"✗ Benchmark workflow failed: {results}")
                    return False
            
            finally:
                if os.path.exists(model_path):
                    os.unlink(model_path)
                
    except Exception as e:
        print(f"✗ Benchmark workflow test failed: {e}")
        return False


def test_submission_workflow():
    """Test complete submission workflow."""
    print("\n=== Testing Complete Submission Workflow ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        with patch('submission.SAIClient') as mock_sai_class, \
             patch('submission.SAC') as mock_sac_class:
            
            mock_sai_class.return_value = create_mock_sai_client()
            mock_model = Mock()
            mock_model.predict.return_value = (np.random.uniform(-1, 1, 7), None)
            mock_sac_class.load.return_value = mock_model
            
            # Setup manager
            manager.initialize_sai_client()
            manager.create_environment()
            
            with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
                model_path = tmp_file.name
            
            try:
                manager.load_trained_model(model_path)
                
                # Submit model
                results = manager.submit_model("test_submission")
                
                if results['success'] and results['submission_name'] == "test_submission":
                    print("✓ Submission workflow successful")
                    return True
                else:
                    print(f"✗ Submission workflow failed: {results}")
                    return False
            
            finally:
                if os.path.exists(model_path):
                    os.unlink(model_path)
                
    except Exception as e:
        print(f"✗ Submission workflow test failed: {e}")
        return False


def test_watch_workflow():
    """Test watch workflow."""
    print("\n=== Testing Watch Workflow ===")
    
    try:
        manager = SAISubmissionManager("test-competition")
        
        with patch('submission.SAIClient') as mock_sai_class, \
             patch('submission.SAC') as mock_sac_class:
            
            mock_sai_class.return_value = create_mock_sai_client()
            mock_model = Mock()
            mock_model.predict.return_value = (np.random.uniform(-1, 1, 7), None)
            mock_sac_class.load.return_value = mock_model
            
            # Setup manager
            manager.initialize_sai_client()
            manager.create_environment()
            
            with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
                model_path = tmp_file.name
            
            try:
                manager.load_trained_model(model_path)
                
                # Watch model
                results = manager.watch_model(n_episodes=2)
                
                if results['watch_completed']:
                    print("✓ Watch workflow successful")
                    return True
                else:
                    print(f"✗ Watch workflow failed: {results}")
                    return False
            
            finally:
                if os.path.exists(model_path):
                    os.unlink(model_path)
                
    except Exception as e:
        print(f"✗ Watch workflow test failed: {e}")
        return False


def main():
    """Run all submission workflow tests."""
    print("Starting Submission Workflow Tests")
    print("=" * 50)
    
    tests = [
        test_submission_manager_initialization,
        test_mock_sai_client_initialization,
        test_environment_creation,
        test_model_loading,
        test_validation,
        test_benchmark_workflow,
        test_submission_workflow,
        test_watch_workflow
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
        print("✓ All submission workflow tests passed!")
        return True
    else:
        print(f"✗ {total - passed} tests failed")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)