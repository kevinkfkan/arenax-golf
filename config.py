"""
Configuration management for Franka Golf RL training.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
import os
import json
import yaml
from pathlib import Path


@dataclass
class SACConfig:
    """SAC hyperparameter configuration."""
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    ent_coef: Union[str, float] = 'auto'
    net_arch: List[int] = field(default_factory=lambda: [256, 256])
    batch_size: int = 256
    buffer_size: int = 1000000
    learning_starts: int = 10000
    train_freq: int = 1
    gradient_steps: int = 1
    target_update_interval: int = 1
    
    def __post_init__(self):
        self.validate()
    
    def validate(self):
        """Validate SAC configuration parameters."""
        if not 0 < self.learning_rate <= 1:
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}")
        if not 0 < self.gamma <= 1:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if not 0 < self.tau <= 1:
            raise ValueError(f"tau must be in (0, 1], got {self.tau}")
        if isinstance(self.ent_coef, str) and self.ent_coef != 'auto':
            raise ValueError(f"ent_coef must be 'auto' or a float, got {self.ent_coef}")
        if isinstance(self.ent_coef, float) and self.ent_coef < 0:
            raise ValueError(f"ent_coef must be non-negative, got {self.ent_coef}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.buffer_size <= 0:
            raise ValueError(f"buffer_size must be positive, got {self.buffer_size}")
        if self.learning_starts < 0:
            raise ValueError(f"learning_starts must be non-negative, got {self.learning_starts}")
        if len(self.net_arch) == 0:
            raise ValueError("net_arch cannot be empty")
        if any(n <= 0 for n in self.net_arch):
            raise ValueError("All network architecture values must be positive")


@dataclass
class TrainingConfig:
    """Training configuration."""
    total_timesteps: int = 500000
    warmup_steps: int = 10000
    eval_frequency: int = 10000
    save_frequency: int = 50000
    log_frequency: int = 1000
    n_eval_episodes: int = 10
    
    def __post_init__(self):
        self.validate()
    
    def validate(self):
        """Validate training configuration parameters."""
        if self.total_timesteps <= 0:
            raise ValueError(f"total_timesteps must be positive, got {self.total_timesteps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}")
        if self.eval_frequency <= 0:
            raise ValueError(f"eval_frequency must be positive, got {self.eval_frequency}")
        if self.save_frequency <= 0:
            raise ValueError(f"save_frequency must be positive, got {self.save_frequency}")
        if self.log_frequency <= 0:
            raise ValueError(f"log_frequency must be positive, got {self.log_frequency}")
        if self.n_eval_episodes <= 0:
            raise ValueError(f"n_eval_episodes must be positive, got {self.n_eval_episodes}")
        if self.warmup_steps >= self.total_timesteps:
            raise ValueError("warmup_steps must be less than total_timesteps")


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    competition_id: str = "franka-ml-hiring"
    normalize_observations: bool = True
    reward_shaping: bool = False
    
    def __post_init__(self):
        self.validate()
    
    def validate(self):
        """Validate environment configuration parameters."""
        if not self.competition_id or not isinstance(self.competition_id, str):
            raise ValueError("competition_id must be a non-empty string")
        if not isinstance(self.normalize_observations, bool):
            raise ValueError("normalize_observations must be a boolean")
        if not isinstance(self.reward_shaping, bool):
            raise ValueError("reward_shaping must be a boolean")


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    sac: SACConfig = field(default_factory=SACConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    model_save_path: str = "models/sac_franka_golf"
    log_dir: str = "logs/"
    
    def __post_init__(self):
        self.validate()
    
    def validate(self):
        """Validate experiment configuration."""
        if not self.model_save_path:
            raise ValueError("model_save_path cannot be empty")
        if not self.log_dir:
            raise ValueError("log_dir cannot be empty")
        
        # Validate sub-configurations
        self.sac.validate()
        self.training.validate()
        self.environment.validate()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for training manager."""
        return {
            'learning_rate': self.sac.learning_rate,
            'gamma': self.sac.gamma,
            'tau': self.sac.tau,
            'ent_coef': self.sac.ent_coef,
            'net_arch': self.sac.net_arch,
            'batch_size': self.sac.batch_size,
            'buffer_size': self.sac.buffer_size,
            'learning_starts': self.sac.learning_starts,
            'train_freq': self.sac.train_freq,
            'gradient_steps': self.sac.gradient_steps,
            'target_update_interval': self.sac.target_update_interval,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """Create configuration from dictionary."""
        sac_config = SACConfig(**config_dict.get('sac', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        environment_config = EnvironmentConfig(**config_dict.get('environment', {}))
        
        return cls(
            sac=sac_config,
            training=training_config,
            environment=environment_config,
            model_save_path=config_dict.get('model_save_path', 'models/sac_franka_golf'),
            log_dir=config_dict.get('log_dir', 'logs/')
        )
    
    def save_to_file(self, filepath: Union[str, Path]):
        """Save configuration to file (JSON or YAML)."""
        filepath = Path(filepath)
        config_dict = {
            'sac': {
                'learning_rate': self.sac.learning_rate,
                'gamma': self.sac.gamma,
                'tau': self.sac.tau,
                'ent_coef': self.sac.ent_coef,
                'net_arch': self.sac.net_arch,
                'batch_size': self.sac.batch_size,
                'buffer_size': self.sac.buffer_size,
                'learning_starts': self.sac.learning_starts,
                'train_freq': self.sac.train_freq,
                'gradient_steps': self.sac.gradient_steps,
                'target_update_interval': self.sac.target_update_interval,
            },
            'training': {
                'total_timesteps': self.training.total_timesteps,
                'warmup_steps': self.training.warmup_steps,
                'eval_frequency': self.training.eval_frequency,
                'save_frequency': self.training.save_frequency,
                'log_frequency': self.training.log_frequency,
                'n_eval_episodes': self.training.n_eval_episodes,
            },
            'environment': {
                'competition_id': self.environment.competition_id,
                'normalize_observations': self.environment.normalize_observations,
                'reward_shaping': self.environment.reward_shaping,
            },
            'model_save_path': self.model_save_path,
            'log_dir': self.log_dir,
        }
        
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if filepath.suffix.lower() in ['.yaml', '.yml']:
            with open(filepath, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        else:
            with open(filepath, 'w') as f:
                json.dump(config_dict, f, indent=2)


def load_config_from_file(filepath: Union[str, Path]) -> ExperimentConfig:
    """Load configuration from file (JSON or YAML)."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Configuration file not found: {filepath}")
    
    try:
        with open(filepath, 'r') as f:
            if filepath.suffix.lower() in ['.yaml', '.yml']:
                config_dict = yaml.safe_load(f)
            else:
                config_dict = json.load(f)
        
        return ExperimentConfig.from_dict(config_dict)
    except Exception as e:
        raise ValueError(f"Failed to load configuration from {filepath}: {e}")


def load_config_from_env() -> Dict[str, Any]:
    """Load configuration overrides from environment variables."""
    env_config = {}
    
    # SAC configuration from environment
    sac_config = {}
    if os.getenv('SAC_LEARNING_RATE'):
        sac_config['learning_rate'] = float(os.getenv('SAC_LEARNING_RATE'))
    if os.getenv('SAC_GAMMA'):
        sac_config['gamma'] = float(os.getenv('SAC_GAMMA'))
    if os.getenv('SAC_TAU'):
        sac_config['tau'] = float(os.getenv('SAC_TAU'))
    if os.getenv('SAC_ENT_COEF'):
        ent_coef = os.getenv('SAC_ENT_COEF')
        sac_config['ent_coef'] = ent_coef if ent_coef == 'auto' else float(ent_coef)
    if os.getenv('SAC_BATCH_SIZE'):
        sac_config['batch_size'] = int(os.getenv('SAC_BATCH_SIZE'))
    if os.getenv('SAC_BUFFER_SIZE'):
        sac_config['buffer_size'] = int(os.getenv('SAC_BUFFER_SIZE'))
    if os.getenv('SAC_LEARNING_STARTS'):
        sac_config['learning_starts'] = int(os.getenv('SAC_LEARNING_STARTS'))
    if os.getenv('SAC_NET_ARCH'):
        # Parse comma-separated list of integers
        net_arch_str = os.getenv('SAC_NET_ARCH')
        sac_config['net_arch'] = [int(x.strip()) for x in net_arch_str.split(',')]
    
    if sac_config:
        env_config['sac'] = sac_config
    
    # Training configuration from environment
    training_config = {}
    if os.getenv('TRAINING_TOTAL_TIMESTEPS'):
        training_config['total_timesteps'] = int(os.getenv('TRAINING_TOTAL_TIMESTEPS'))
    if os.getenv('TRAINING_WARMUP_STEPS'):
        training_config['warmup_steps'] = int(os.getenv('TRAINING_WARMUP_STEPS'))
    if os.getenv('TRAINING_EVAL_FREQUENCY'):
        training_config['eval_frequency'] = int(os.getenv('TRAINING_EVAL_FREQUENCY'))
    if os.getenv('TRAINING_SAVE_FREQUENCY'):
        training_config['save_frequency'] = int(os.getenv('TRAINING_SAVE_FREQUENCY'))
    if os.getenv('TRAINING_LOG_FREQUENCY'):
        training_config['log_frequency'] = int(os.getenv('TRAINING_LOG_FREQUENCY'))
    if os.getenv('TRAINING_N_EVAL_EPISODES'):
        training_config['n_eval_episodes'] = int(os.getenv('TRAINING_N_EVAL_EPISODES'))
    
    if training_config:
        env_config['training'] = training_config
    
    # Environment configuration from environment
    environment_config = {}
    if os.getenv('ENV_COMPETITION_ID'):
        environment_config['competition_id'] = os.getenv('ENV_COMPETITION_ID')
    if os.getenv('ENV_NORMALIZE_OBSERVATIONS'):
        environment_config['normalize_observations'] = os.getenv('ENV_NORMALIZE_OBSERVATIONS').lower() == 'true'
    if os.getenv('ENV_REWARD_SHAPING'):
        environment_config['reward_shaping'] = os.getenv('ENV_REWARD_SHAPING').lower() == 'true'
    
    if environment_config:
        env_config['environment'] = environment_config
    
    # General configuration from environment
    if os.getenv('MODEL_SAVE_PATH'):
        env_config['model_save_path'] = os.getenv('MODEL_SAVE_PATH')
    if os.getenv('LOG_DIR'):
        env_config['log_dir'] = os.getenv('LOG_DIR')
    
    return env_config


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two configuration dictionaries, with override taking precedence."""
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def get_config(config_file: Optional[Union[str, Path]] = None, 
               use_env: bool = True) -> ExperimentConfig:
    """
    Get configuration with optional file and environment variable overrides.
    
    Args:
        config_file: Path to configuration file (JSON or YAML)
        use_env: Whether to apply environment variable overrides
    
    Returns:
        ExperimentConfig: Complete configuration object
    """
    # Start with default configuration
    config = ExperimentConfig()
    config_dict = {
        'sac': {
            'learning_rate': config.sac.learning_rate,
            'gamma': config.sac.gamma,
            'tau': config.sac.tau,
            'ent_coef': config.sac.ent_coef,
            'net_arch': config.sac.net_arch,
            'batch_size': config.sac.batch_size,
            'buffer_size': config.sac.buffer_size,
            'learning_starts': config.sac.learning_starts,
            'train_freq': config.sac.train_freq,
            'gradient_steps': config.sac.gradient_steps,
            'target_update_interval': config.sac.target_update_interval,
        },
        'training': {
            'total_timesteps': config.training.total_timesteps,
            'warmup_steps': config.training.warmup_steps,
            'eval_frequency': config.training.eval_frequency,
            'save_frequency': config.training.save_frequency,
            'log_frequency': config.training.log_frequency,
            'n_eval_episodes': config.training.n_eval_episodes,
        },
        'environment': {
            'competition_id': config.environment.competition_id,
            'normalize_observations': config.environment.normalize_observations,
            'reward_shaping': config.environment.reward_shaping,
        },
        'model_save_path': config.model_save_path,
        'log_dir': config.log_dir,
    }
    
    # Override with file configuration if provided
    if config_file:
        file_config = load_config_from_file(config_file)
        file_config_dict = {
            'sac': {
                'learning_rate': file_config.sac.learning_rate,
                'gamma': file_config.sac.gamma,
                'tau': file_config.sac.tau,
                'ent_coef': file_config.sac.ent_coef,
                'net_arch': file_config.sac.net_arch,
                'batch_size': file_config.sac.batch_size,
                'buffer_size': file_config.sac.buffer_size,
                'learning_starts': file_config.sac.learning_starts,
                'train_freq': file_config.sac.train_freq,
                'gradient_steps': file_config.sac.gradient_steps,
                'target_update_interval': file_config.sac.target_update_interval,
            },
            'training': {
                'total_timesteps': file_config.training.total_timesteps,
                'warmup_steps': file_config.training.warmup_steps,
                'eval_frequency': file_config.training.eval_frequency,
                'save_frequency': file_config.training.save_frequency,
                'log_frequency': file_config.training.log_frequency,
                'n_eval_episodes': file_config.training.n_eval_episodes,
            },
            'environment': {
                'competition_id': file_config.environment.competition_id,
                'normalize_observations': file_config.environment.normalize_observations,
                'reward_shaping': file_config.environment.reward_shaping,
            },
            'model_save_path': file_config.model_save_path,
            'log_dir': file_config.log_dir,
        }
        config_dict = merge_configs(config_dict, file_config_dict)
    
    # Override with environment variables if enabled
    if use_env:
        env_config = load_config_from_env()
        if env_config:
            config_dict = merge_configs(config_dict, env_config)
    
    return ExperimentConfig.from_dict(config_dict)


def get_default_config() -> ExperimentConfig:
    """Get default configuration for Franka Golf training."""
    return ExperimentConfig()