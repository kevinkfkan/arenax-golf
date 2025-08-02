#!/usr/bin/env python3
"""
Franka Golf RL Training - Clean and Simple

Pure competition rewards approach for genuine golf learning.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

# Core imports
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.utils import get_device
import gymnasium as gym

# SAI imports
from sai_rl import SAIClient

# Local imports
from config import get_default_config
from env_wrapper import FrankaGolfWrapper


def create_environment():
    """Create and wrap the Franka Golf environment."""
    print("Creating Franka Golf environment...")
    
    # Initialize SAI client
    client = SAIClient(competition="franka-ml-hiring")
    env = client.env()
    
    # Wrap environment
    wrapped_env = FrankaGolfWrapper(env, normalize_obs=True)
    wrapped_env.set_reward_shaping(False)  # Pure competition rewards
    
    print("✓ Environment created successfully")
    return wrapped_env


def create_model(env, config):
    """Create SAC model with configuration."""
    print("Creating SAC model...")
    
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=config.sac.learning_rate,
        gamma=config.sac.gamma,
        tau=config.sac.tau,
        ent_coef=config.sac.ent_coef,
        batch_size=config.sac.batch_size,
        buffer_size=config.sac.buffer_size,
        learning_starts=config.sac.learning_starts,
        train_freq=config.sac.train_freq,
        gradient_steps=config.sac.gradient_steps,
        target_update_interval=config.sac.target_update_interval,
        policy_kwargs={"net_arch": config.sac.net_arch},
        device=get_device("auto"),
        verbose=1
    )
    
    print(f"✓ SAC model created on device: {model.device}")
    return model


def train_model(model, config):
    """Train the model."""
    print(f"🚀 Starting training for {config.training.total_timesteps:,} timesteps")
    print("📊 Using pure competition rewards - no artificial shaping")
    
    # Create models directory
    Path("models").mkdir(exist_ok=True)
    
    # Train
    model.learn(
        total_timesteps=config.training.total_timesteps,
        progress_bar=True
    )
    
    # Save final model
    model_path = f"models/franka_golf_pure_{config.training.total_timesteps}.zip"
    model.save(model_path)
    print(f"✅ Model saved: {model_path}")
    
    return model_path


def evaluate_model(model, env, n_episodes=5):
    """Evaluate trained model."""
    print(f"📊 Evaluating model over {n_episodes} episodes...")
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"  Episode {episode + 1}: Reward={episode_reward:.3f}, Length={episode_length}")
    
    mean_reward = np.mean(episode_rewards)
    mean_length = np.mean(episode_lengths)
    
    print(f"📈 Results:")
    print(f"  Mean Reward: {mean_reward:.3f}")
    print(f"  Mean Length: {mean_length:.1f}")
    
    return mean_reward, mean_length


def visualize_model(model_path, n_episodes=3):
    """Visualize a trained model."""
    print(f"🎬 Visualizing model: {model_path}")
    
    # Create environment with rendering
    env = create_environment()
    
    # Load model
    model = SAC.load(model_path)
    print("✅ Model loaded successfully")
    
    # Run episodes
    for episode in range(n_episodes):
        print(f"\n🎬 Episode {episode + 1}/{n_episodes}")
        
        obs, _ = env.reset()
        episode_reward = 0
        step = 0
        done = False
        
        while not done and step < 650:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            step += 1
            done = terminated or truncated
            
            # Print progress every 50 steps
            if step % 50 == 0:
                print(f"  Step {step}: reward={reward:.2f}")
        
        print(f"  Episode {episode + 1} complete: Total reward={episode_reward:.3f}, Steps={step}")
    
    env.close()


def list_models():
    """List available trained models."""
    print("🤖 Available Models")
    print("=" * 50)
    
    models_dir = Path("models")
    if not models_dir.exists():
        print("❌ No models directory found")
        return
    
    model_files = list(models_dir.glob("*.zip"))
    if not model_files:
        print("❌ No trained models found")
        return
    
    for i, model_path in enumerate(sorted(model_files), 1):
        stat = model_path.stat()
        size_mb = stat.st_size / (1024 * 1024)
        modified = datetime.fromtimestamp(stat.st_mtime)
        
        print(f"{i}. {model_path.name}")
        print(f"   Size: {size_mb:.1f} MB")
        print(f"   Modified: {modified.strftime('%Y-%m-%d %H:%M:%S')}")
        print()


def main():
    """Main execution with command line interface."""
    parser = argparse.ArgumentParser(description="Franka Golf RL Training")
    parser.add_argument("--train", action="store_true", help="Train a new model")
    parser.add_argument("--visualize", type=str, help="Visualize a trained model")
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--episodes", type=int, default=3, help="Episodes for visualization")
    
    args = parser.parse_args()
    
    if args.list:
        list_models()
        return
    
    if args.visualize:
        if not Path(args.visualize).exists():
            print(f"❌ Model not found: {args.visualize}")
            return
        visualize_model(args.visualize, args.episodes)
        return
    
    if args.train:
        print("🎯 Franka Golf RL Training - Pure Competition Rewards")
        print("=" * 60)
        
        # Get configuration
        config = get_default_config()
        
        # Override for pure competition approach
        config.training.total_timesteps = 500000  # Longer for sparse rewards
        
        print(f"Configuration:")
        print(f"  Timesteps: {config.training.total_timesteps:,}")
        print(f"  Learning Rate: {config.sac.learning_rate}")
        print(f"  Network: {config.sac.net_arch}")
        print(f"  Device: {get_device('auto')}")
        
        # Create environment
        env = create_environment()
        
        # Create and train model
        model = create_model(env, config)
        model_path = train_model(model, config)
        
        # Evaluate
        mean_reward, mean_length = evaluate_model(model, env)
        
        # Summary
        print(f"\n🎉 Training Complete!")
        print(f"  Model: {model_path}")
        print(f"  Performance: {mean_reward:.3f} reward, {mean_length:.1f} steps")
        
        env.close()
        return
    
    # No arguments - show help and list models
    parser.print_help()
    print("\n" + "=" * 50)
    list_models()


if __name__ == "__main__":
    main()