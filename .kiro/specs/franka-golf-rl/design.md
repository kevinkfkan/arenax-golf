# Design Document

## Overview

This design outlines a reinforcement learning solution for the Franka Golf challenge, focusing on the most suitable approach for learning complex manipulation skills in a continuous control environment. The system will implement a modern RL algorithm optimized for sample efficiency and stable learning in robotics tasks.

## Architecture

### Algorithm Selection: Soft Actor-Critic (SAC) via Stable Baselines3

After analyzing the task characteristics, **Soft Actor-Critic (SAC)** implemented through **Stable Baselines3** is selected for the following reasons:

1. **Sample Efficiency**: SAC is known for excellent sample efficiency, crucial for complex manipulation tasks
2. **Continuous Control**: Native support for continuous action spaces without action space discretization
3. **Entropy Regularization**: Built-in exploration through maximum entropy objective, ideal for complex multi-stage tasks
4. **Stability**: Off-policy learning with automatic temperature tuning provides stable training
5. **Manipulation Tasks**: Proven effectiveness in robotic manipulation benchmarks
6. **Production Ready**: Stable Baselines3 provides a well-tested, optimized implementation
7. **SAI Compatibility**: SB3 models are supported by the SAI platform with minimal integration effort

### System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Environment   │◄──►│  Stable-Baselines3│◄──►│  Built-in       │
│  (Franka Golf)  │    │   SAC Model      │    │  Replay Buffer  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │   SB3 Components │
                    │  - Policy Network │
                    │  - Q-Networks     │
                    │  - Target Updates │
                    │  - Auto Entropy   │
                    └──────────────────┘
```

## Components and Interfaces

### 1. Training Manager (`training.py`)

**SB3 Integration Layer:**
- **Model Initialization**: Configure SAC with custom hyperparameters
- **Training Loop**: Manage SB3 model.learn() with callbacks
- **Progress Monitoring**: Track training metrics and performance
- **Model Persistence**: Handle save/load operations

**Key Methods:**
```python
class TrainingManager:
    def __init__(self, env, config)
    def create_model(self)  # Initialize SB3 SAC model
    def train(self, total_timesteps)  # Execute training
    def evaluate(self, n_episodes)  # Performance evaluation
    def save_model(self, path)  # Model persistence
```

### 2. Environment Wrapper (`env_wrapper.py`)

**Environment Preprocessing:**
- **Observation Normalization**: Scale observations for better learning
- **Reward Shaping**: Optional reward modifications for faster learning
- **Action Scaling**: Ensure proper action space handling
- **Episode Monitoring**: Track task-specific metrics

**Features:**
- Gymnasium-compatible wrapper for SB3 integration
- Optional observation filtering and normalization
- Reward logging and analysis
- Episode statistics collection

### 3. Configuration Management (`config.py`)

**Hyperparameter Configuration:**
- **SAC Parameters**: Learning rates, network architecture, entropy settings
- **Training Settings**: Timesteps, evaluation frequency, logging
- **Environment Settings**: Wrapper configurations and preprocessing
- **Experiment Tracking**: Model versioning and result storage

### 4. Main Execution (`main.py`)

**Integration Layer:**
- SAI client initialization and environment setup
- SB3 model configuration and instantiation
- Training orchestration with progress monitoring
- Model evaluation and benchmarking
- SAI platform submission with proper action functions

### 5. Utilities (`utils.py`)

**Helper Functions:**
- **Action Functions**: Custom action processing for SAI submission
- **Evaluation Metrics**: Task-specific performance measurements
- **Logging**: Training progress and performance tracking
- **Visualization**: Optional training curve plotting

## Data Models

### State Representation (31 dimensions)
```python
observation = {
    'joint_positions': np.array(9),      # Robot joint states
    'joint_velocities': np.array(9),     # Joint velocities  
    'ball_position': np.array(3),        # Ball [x, y, z]
    'club_position': np.array(3),        # Club [x, y, z]
    'club_orientation': np.array(4),     # Club quaternion [w, x, y, z]
    'hole_position': np.array(3)         # Hole [x, y, z]
}
```

### Action Space (7 dimensions)
```python
action = {
    'ee_position_delta': np.array(3),    # End-effector Δ[x, y, z]
    'ee_orientation_delta': np.array(3), # End-effector Δ[roll, pitch, yaw]
    'gripper_control': float             # Gripper open/close [-1, 1]
}
```

### Experience Tuple
```python
experience = {
    'state': np.array(31),
    'action': np.array(7), 
    'reward': float,
    'next_state': np.array(31),
    'done': bool
}
```

## Error Handling

### Training Stability
- **Gradient Clipping**: Prevent exploding gradients during network updates
- **Learning Rate Scheduling**: Adaptive learning rates based on training progress
- **Early Stopping**: Halt training if performance degrades significantly
- **Checkpoint Recovery**: Resume training from saved states on failures

### Environment Robustness
- **Episode Timeout Handling**: Manage 650-step episode limits gracefully
- **Termination Condition Processing**: Handle all four termination scenarios
- **Action Clipping**: Ensure actions remain within valid bounds
- **Observation Validation**: Check for NaN/inf values in observations

### SAI Platform Integration
- **Model Compatibility**: Ensure PyTorch nn.Module compliance
- **Action Function Validation**: Test action scaling and bounds
- **Submission Error Handling**: Retry mechanisms for network issues

## Testing Strategy

### Unit Testing
- **Network Architecture**: Verify forward passes and gradient flows
- **Replay Buffer**: Test storage, sampling, and capacity management
- **SAC Algorithm**: Validate policy and value updates
- **Action Processing**: Confirm proper action scaling and bounds

### Integration Testing
- **Environment Interaction**: Test full agent-environment loops
- **Training Pipeline**: Verify end-to-end training functionality
- **Model Persistence**: Test save/load operations
- **SAI Integration**: Validate platform compatibility

### Performance Testing
- **Sample Efficiency**: Compare learning curves against baselines
- **Convergence Analysis**: Monitor training stability and final performance
- **Benchmark Evaluation**: Test against SAI platform benchmarks
- **Ablation Studies**: Evaluate hyperparameter sensitivity

### Task-Specific Testing
- **Club Approach**: Measure end-effector positioning accuracy
- **Grasping Success**: Track gripper control effectiveness
- **Ball Manipulation**: Evaluate ball-to-hole distance improvements
- **Episode Completion**: Monitor success rates and failure modes

## Hyperparameter Configuration

### SB3 SAC Parameters
```python
sac_config = {
    'learning_rate': 3e-4,           # Adam optimizer learning rate
    'gamma': 0.99,                   # Discount factor
    'tau': 0.005,                    # Target network soft update rate
    'ent_coef': 'auto',              # Automatic entropy coefficient tuning
    'net_arch': [256, 256],          # Policy and value network architecture
    'batch_size': 256,               # Training batch size
    'buffer_size': 1000000,          # Replay buffer capacity
    'learning_starts': 10000,        # Steps before training begins
    'train_freq': 1,                 # Training frequency
    'gradient_steps': 1,             # Gradient steps per update
    'target_update_interval': 1,     # Target network update frequency
    'use_sde': False,                # State-dependent exploration
    'policy_kwargs': {               # Additional policy arguments
        'net_arch': [256, 256],
        'activation_fn': torch.nn.ReLU
    }
}
```

### Training Configuration
```python
training_config = {
    'total_timesteps': 500000,       # Total training steps
    'warmup_steps': 10000,           # Random action exploration
    'eval_frequency': 10000,         # Evaluation interval
    'save_frequency': 50000,         # Model checkpoint interval
    'log_frequency': 1000            # Progress logging interval
}
```

This design prioritizes sample efficiency and stability while maintaining the flexibility to adapt to the specific challenges of the Franka Golf environment. The modular architecture allows for easy experimentation with different network architectures and hyperparameters.