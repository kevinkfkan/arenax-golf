# Franka Golf RL - Reinforcement Learning for Robotic Golf

A comprehensive reinforcement learning solution for the ArenaX Labs ML Hiring Campaign's Franka Golf challenge. This project implements a Soft Actor-Critic (SAC) agent using Stable Baselines3 to train a 7-DOF Franka robotic arm to play mini-golf by grasping a club, striking a ball, and guiding it toward a hole.

## 🎯 Project Overview

The Franka Golf environment challenges agents to complete a complex manipulation task requiring:
- **Precise grasping** of a golf club with proper alignment
- **Dynamic coordination** for effective ball striking
- **Spatial reasoning** to guide the ball toward the target hole
- **Continuous control** in a high-dimensional action space (7 DOF)

This implementation uses SAC (Soft Actor-Critic) for its sample efficiency and proven effectiveness in continuous control robotics tasks.

## 🚀 Quick Start

### Prerequisites

- Python 3.13+
- UV package manager (recommended) or pip
- Access to SAI platform with "franka-ml-hiring" competition

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd franka-golf-rl
```

2. **Install dependencies:**
```bash
uv sync
```

3. **Verify SAI connectivity:**
```bash
python train.py --help
```

### Basic Training

**Start basic training:**
```bash
python train.py --train
```

**Advanced training with comprehensive logging:**
```bash
python main.py --train --timesteps 500000 --advanced-training --use-wandb
```

**Hyperparameter optimization:**
```bash
python main.py --hyperparameter-optimization --optimization-trials 20
```

## 📁 Project Structure

```
franka-golf-rl/
├── simple_focused_training.py  # 🎯 MAIN SCRIPT - Simplified training & visualization
├── env_wrapper.py              # Environment with grasping-focused reward shaping
├── training.py                 # SAC training manager with MuJoCo visualization
├── config.py                   # Configuration management
├── submission.py               # SAI platform integration
├── main.py                     # Advanced training features (optional)
├── utils.py                    # Utility functions
├── logging_utils.py            # Logging system
├── monitoring_callbacks.py     # Training callbacks
├── docs/                       # Documentation
├── tests/                      # Test suite
└── models/                     # Saved models directory
```

## 🎮 Usage Examples

### 🎯 Simplified Training & Visualization (Recommended)

```bash
# Train a new model with grasping-focused rewards
python simple_focused_training.py --train

# List all available trained models
python simple_focused_training.py --list

# Visualize a specific model
python simple_focused_training.py --visualize models/sac_franka_golf_final.zip

# Show help and available models
python simple_focused_training.py
```

### Advanced Training Modes

**1. Standard Training:**
```bash
# Basic training with default parameters
python main.py --train --timesteps 100000

# Training with custom timesteps and logging
python main.py --train --timesteps 500000 --use-wandb --wandb-project my-project
```

**2. Advanced Training Techniques:**
```bash
# Ensemble training with multiple models
python main.py --train --advanced-training --ensemble-size 5 --timesteps 200000

# Training with early stopping
python main.py --train --advanced-training --early-stopping --timesteps 500000

# Curriculum learning with reward shaping
python main.py --train --curriculum-learning --reward-shaping --timesteps 300000
```

**3. Hyperparameter Optimization:**
```bash
# Run hyperparameter search
python main.py --hyperparameter-optimization --optimization-trials 50

# Optimize with custom timesteps per trial
python main.py --hyperparameter-optimization --optimization-trials 20 --timesteps 50000
```

### Model Evaluation and Submission

**Evaluate a trained model:**
```python
from training import TrainingManager
from config import get_default_config
from env_wrapper import FrankaGolfWrapper

# Load and evaluate model
config = get_default_config()
env = create_wrapped_environment(config)
trainer = TrainingManager(env, config)
trainer.load_model("models/sac_franka_golf_final")
results = trainer.evaluate(n_episodes=20)
print(f"Mean reward: {results['mean_reward']:.3f}")
```

**Submit to SAI platform:**
```python
from submission import quick_submission

# Quick submission with trained model
quick_submission(
    model_path="models/sac_franka_golf_final",
    model_name="franka-golf-sac-v1"
)
```

## ⚙️ Configuration

The system uses a hierarchical configuration system supporting:
- **Default configurations** in `config.py`
- **File-based configs** (JSON/YAML)
- **Environment variable overrides**

### Key Configuration Parameters

**SAC Hyperparameters:**
```python
sac_config = {
    'learning_rate': 3e-4,      # Adam optimizer learning rate
    'gamma': 0.99,              # Discount factor
    'tau': 0.005,               # Target network update rate
    'batch_size': 256,          # Training batch size
    'buffer_size': 1000000,     # Replay buffer capacity
    'net_arch': [256, 256],     # Network architecture
}
```

**Training Settings:**
```python
training_config = {
    'total_timesteps': 500000,   # Total training steps
    'eval_frequency': 10000,     # Evaluation interval
    'save_frequency': 50000,     # Model save interval
    'n_eval_episodes': 10,       # Episodes per evaluation
}
```

### Environment Variables

Override configurations using environment variables:
```bash
export SAC_LEARNING_RATE=1e-4
export SAC_BATCH_SIZE=512
export TRAINING_TOTAL_TIMESTEPS=1000000
python main.py --train
```

## 📊 Monitoring and Logging

The system provides comprehensive logging and monitoring:

**Built-in Logging:**
- Training progress and metrics
- Model performance evaluations
- Task-specific statistics (grasping success, ball movement)
- TensorBoard integration
- Comprehensive HTML dashboards

**Weights & Biases Integration:**
```bash
python main.py --train --use-wandb --wandb-project franka-golf-rl
```

**Visualization Tools:**
```bash
# Create visualizations from existing logs
python main.py --create-visualizations logs/experiment_20240101_120000
```

## 🧪 Testing

Run the comprehensive test suite:
```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_training.py -v
python -m pytest tests/test_env_wrapper.py -v
python -m pytest tests/test_sac_model.py -v

# Run integration tests
python -m pytest tests/test_submission_workflow.py -v
```

## 🔧 Advanced Features

### Ensemble Training
Train multiple models with different seeds for improved robustness:
```python
ensemble_results = trainer.train_with_ensemble(
    n_models=5,
    total_timesteps=200000
)
```

### Early Stopping
Prevent overfitting with automatic early stopping:
```python
training_results = trainer.train_with_early_stopping(
    total_timesteps=500000,
    patience=5,
    min_delta=0.01
)
```

### Hyperparameter Optimization
Automated hyperparameter search using Optuna:
```python
optimization_results = trainer.optimize_hyperparameters(
    hyperparameter_space={
        'learning_rate': {'type': 'loguniform', 'low': 1e-5, 'high': 1e-2},
        'gamma': {'type': 'uniform', 'low': 0.95, 'high': 0.999},
        'batch_size': {'type': 'choice', 'choices': [128, 256, 512]}
    },
    n_trials=50
)
```

## 📈 Performance Metrics

The system tracks comprehensive performance metrics:

**Task-Specific Metrics:**
- Club approach distance and alignment
- Grasping success rate
- Ball-to-hole distance improvement
- Episode completion rate

**Training Metrics:**
- Reward progression
- Policy entropy
- Q-function values
- Training stability indicators

**Evaluation Metrics:**
- Mean episode reward
- Success rate
- Episode length statistics
- Failure mode analysis

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📚 Documentation

- **[Setup Guide](docs/SETUP_GUIDE.md)** - Detailed installation and setup instructions
- **[Training Guide](docs/TRAINING_GUIDE.md)** - Best practices and hyperparameter recommendations
- **[API Reference](docs/API_REFERENCE.md)** - Complete code documentation
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** - Common issues and solutions

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- ArenaX Labs for the Franka Golf challenge
- Stable Baselines3 team for the excellent RL library
- SAI platform for seamless model deployment
- OpenAI for the SAC algorithm implementation

## 📞 Support

For questions and support:
- Check the [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- Review existing [Issues](../../issues)
- Create a new issue with detailed information

---

**Happy Training! 🤖⛳**