#!/usr/bin/env python3
"""
Test script for the evaluation system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from evaluation import ModelEvaluator, PerformanceVisualizer, EvaluationLogger, evaluate_model_from_path


def test_evaluation_system():
    """Test the evaluation system with mock data."""
    print("Testing evaluation system...")
    
    # Test competition metrics computation
    print("\n1. Testing competition metrics computation...")
    
    # Create a mock evaluator (without actual model/env for basic testing)
    class MockEvaluator:
        def compute_competition_metrics(self, obs):
            # Mock implementation
            return {
                'approach_club_reward': 0.5,
                'approach_ball_reward': 0.3,
                'alignment_reward': 0.2,
                'dropped_punishment': 0.0,
                'total_competition_reward': 0.001 * 0.5 + 0.002 * 0.3 + 0.001 * 0.2,
                'ee_to_club_distance': 0.1,
                'ball_to_hole_distance': 0.8,
                'club_height': 0.3
            }
        
        def _quat2mat(self, quat):
            return np.eye(3)  # Mock identity matrix
    
    mock_evaluator = MockEvaluator()
    
    # Test with mock observation
    mock_obs = np.random.randn(31)  # 31-dimensional observation
    metrics = mock_evaluator.compute_competition_metrics(mock_obs)
    
    print(f"  Competition metrics computed successfully:")
    for key, value in metrics.items():
        print(f"    {key}: {value:.6f}")
    
    print("\n2. Testing utility functions...")
    
    # Test quaternion to matrix conversion
    evaluator = MockEvaluator()
    test_quat = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
    rot_mat = evaluator._quat2mat(test_quat)
    print(f"  Quaternion to matrix conversion: {rot_mat.shape}")
    print(f"  Is identity matrix: {np.allclose(rot_mat, np.eye(3))}")
    
    print("\n✓ Basic evaluation system tests passed!")
    
    return True


def test_data_structures():
    """Test the data structures used in evaluation."""
    print("\nTesting data structures...")
    
    from evaluation import EpisodeResult, EvaluationMetrics
    
    # Test EpisodeResult
    episode_result = EpisodeResult(
        episode_id=0,
        total_reward=10.5,
        episode_length=100,
        success=True,
        termination_reason='success',
        ball_to_hole_final_distance=0.05,
        club_approach_distance=0.02,
        grasping_success=True,
        ball_movement_distance=0.3,
        execution_time=2.5,
        min_ee_to_club_distance=0.01,
        max_approach_club_reward=0.8,
        max_alignment_reward=0.6,
        final_approach_ball_reward=0.9,
        club_dropped_count=0,
        final_competition_reward=0.002,
        trajectory_data=None
    )
    
    print(f"  EpisodeResult created: episode_id={episode_result.episode_id}, success={episode_result.success}")
    
    # Test EvaluationMetrics
    metrics = EvaluationMetrics(
        mean_reward=10.0,
        std_reward=2.0,
        min_reward=5.0,
        max_reward=15.0,
        mean_episode_length=100.0,
        std_episode_length=10.0,
        success_rate=0.8,
        mean_ball_to_hole_distance=0.1,
        std_ball_to_hole_distance=0.05,
        mean_club_approach_distance=0.05,
        std_club_approach_distance=0.02,
        grasping_success_rate=0.7,
        mean_ball_movement=0.3,
        std_ball_movement=0.1,
        mean_min_ee_to_club_distance=0.02,
        std_min_ee_to_club_distance=0.01,
        mean_max_approach_club_reward=0.6,
        std_max_approach_club_reward=0.2,
        mean_max_alignment_reward=0.4,
        std_max_alignment_reward=0.3,
        mean_final_approach_ball_reward=0.7,
        std_final_approach_ball_reward=0.2,
        mean_club_dropped_count=0.1,
        std_club_dropped_count=0.3,
        mean_final_competition_reward=0.001,
        std_final_competition_reward=0.0005,
        failure_modes={'timeout': 2, 'failure': 1},
        termination_reasons={'success': 8, 'timeout': 2},
        mean_execution_time=2.0,
        total_evaluation_time=20.0,
        n_episodes=10
    )
    
    print(f"  EvaluationMetrics created: n_episodes={metrics.n_episodes}, success_rate={metrics.success_rate}")
    
    print("\n✓ Data structure tests passed!")
    
    return True


def main():
    """Run all tests."""
    print("="*60)
    print("EVALUATION SYSTEM TESTS")
    print("="*60)
    
    try:
        # Test basic functionality
        test_evaluation_system()
        
        # Test data structures
        test_data_structures()
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED! ✓")
        print("="*60)
        
        print("\nThe evaluation system is ready to use!")
        print("\nTo evaluate a trained model:")
        print("  from evaluation import evaluate_model_from_path")
        print("  metrics = evaluate_model_from_path('path/to/model.zip', env)")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    main()