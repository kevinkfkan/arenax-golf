# Franka Golf RL - Migration Guide

## 🎯 Project Overview

Clean, simplified Franka Golf RL training using **pure competition rewards only**.

## 📁 Core Files (Essential)

```
train.py              # Main training script - START HERE
env_wrapper.py         # Environment wrapper
config.py             # Configuration management
utils.py              # Utility functions
submission.py         # SAI platform integration
pyproject.toml        # Dependencies
```

## 🚀 Quick Start

```bash
# Install dependencies
uv sync

# Train a model (500k timesteps, pure competition rewards)
python train.py --train

# List available models
python train.py --list

# Visualize a trained model
python train.py --visualize models/your_model.zip

# Help
python train.py --help
```

## 🎯 Key Features

- **Pure Competition Rewards**: No artificial reward shaping
- **GPU Support**: Automatic CUDA detection (RTX 3070 ready)
- **Simple Interface**: Single script for all operations
- **Clean Architecture**: Minimal complexity, maximum clarity

## 📊 Training Configuration

- **Algorithm**: SAC (Soft Actor-Critic)
- **Timesteps**: 500,000 (longer for sparse rewards)
- **Network**: [256, 256] hidden layers
- **Batch Size**: 256
- **Learning Rate**: 3e-4
- **Device**: Auto-detected (CUDA if available)

## 🔧 Dependencies

- Python 3.8+
- UV package manager
- PyTorch (CUDA support recommended)
- Stable Baselines3
- SAI RL platform
- Gymnasium

All dependencies managed via `uv.lock` for reproducible builds.

## 📂 Optional Directories

- `docs/` - Documentation (reference only)
- `tests/` - Test suite (for development)
- `models/` - Saved models (created during training)
- `logs/` - Training logs (created during training)

## 🎯 Philosophy

This project follows a **clean slate approach**:

1. Start with pure competition rewards
2. Measure genuine performance
3. Add reward shaping incrementally if needed
4. Keep complexity minimal

## 🚀 Migration Checklist

- [ ] Copy core files to new machine
- [ ] Install dependencies: `uv sync`
- [ ] Test SAI connectivity: `python -c "from sai_rl import SAIClient; print('✓ SAI OK')"`
- [ ] Test CUDA: `python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"`
- [ ] Run training: `python train.py --train`

## 💡 Tips for RTX 3070

- Training should be 3-5x faster than CPU
- Monitor GPU usage: `nvidia-smi`
- Expect ~5000-10000 timesteps/second
- Total training time: ~1-2 hours (vs 4-8 hours on CPU)

Ready to train some golf! 🏌️‍♂️
