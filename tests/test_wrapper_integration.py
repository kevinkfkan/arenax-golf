"""
Integration test for the FrankaGolfWrapper with actual SAI environment.
"""

import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import initialize_sai_client, create_environment
from env_wrapper import FrankaGolfWrapper
from config import get_default_config


def test_wrapper_integration():
    """Test the wrapper with the actual SAI environment."""
    print("=== Testing FrankaGolfWrapper Integration ===")
    
    try:
        # Initialize SAI client and create environment
        sai_client = initialize_sai_client("franka-ml-hiring")
        base_env = create_environment(sai_client)
        
        # Create wrapped environment
        print("Creating wrapped environment...")
        wrapped_env = FrankaGolfWrapper(base_env, normalize_obs=True)
        print("✓ Wrapped environment created successfully")
        
        # Test reset
        print("Testing environment reset...")
        obs, info = wrapped_env.reset()
        print(f"✓ Reset successful, observation shape: {obs.shape}, dtype: {obs.dtype}")
        
        # Test a few steps
        print("Testing environment steps...")
        for i in range(5):
            action = wrapped_env.action_space.sample()
            obs, reward, terminated, truncated, info = wrapped_env.step(action)
            print(f"  Step {i+1}: reward={reward:.6f}, terminated={terminated}, truncated={truncated}")
            
            if terminated or truncated:
                print(f"  Episode ended at step {i+1}")
                break
        
        # Test statistics
        print("Testing statistics collection...")
        stats = wrapped_env.get_episode_statistics()
        print(f"✓ Episode statistics: {stats}")
        
        task_metrics = wrapped_env.get_task_metrics()
        print(f"✓ Task metrics: {task_metrics}")
        
        norm_stats = wrapped_env.get_normalization_stats()
        print(f"✓ Normalization stats - count: {norm_stats['count']}")
        
        # Clean up
        wrapped_env.close()
        print("✓ Integration test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Integration test failed: {e}")
        return False


if __name__ == "__main__":
    success = test_wrapper_integration()
    exit(0 if success else 1)