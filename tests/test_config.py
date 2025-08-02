"""
Tests for configuration management system.
"""

import pytest
import json
import yaml
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    SACConfig, TrainingConfig, EnvironmentConfig, ExperimentConfig,
    load_config_from_file, load_config_from_env, merge_configs, get_config,
    get_default_config
)


class TestSACConfig:
    """Test SAC configuration validation."""
    
    def test_default_values(self):
        """Test default SAC configuration values."""
        config = SACConfig()
        assert config.learning_rate == 3e-4
        assert config.gamma == 0.99
        assert config.tau == 0.005
        assert config.ent_coef == 'auto'
        assert config.net_arch == [256, 256]
        assert config.batch_size == 256
        assert config.buffer_size == 1000000
        assert config.learning_starts == 10000
        assert config.train_freq == 1
        assert config.gradient_steps == 1
        assert config.target_update_interval == 1
    
    def test_valid_configuration(self):
        """Test valid SAC configuration."""
        config = SACConfig(
            learning_rate=1e-3,
            gamma=0.95,
            tau=0.01,
            ent_coef=0.2,
            net_arch=[128, 128],
            batch_size=128,
            buffer_size=500000,
            learning_starts=5000
        )
        # Should not raise any exceptions
        config.validate()
    
    def test_invalid_learning_rate(self):
        """Test invalid learning rate validation."""
        with pytest.raises(ValueError, match="learning_rate must be in"):
            SACConfig(learning_rate=0)
        
        with pytest.raises(ValueError, match="learning_rate must be in"):
            SACConfig(learning_rate=1.5)
    
    def test_invalid_gamma(self):
        """Test invalid gamma validation."""
        with pytest.raises(ValueError, match="gamma must be in"):
            SACConfig(gamma=0)
        
        with pytest.raises(ValueError, match="gamma must be in"):
            SACConfig(gamma=1.1)
    
    def test_invalid_tau(self):
        """Test invalid tau validation."""
        with pytest.raises(ValueError, match="tau must be in"):
            SACConfig(tau=0)
        
        with pytest.raises(ValueError, match="tau must be in"):
            SACConfig(tau=1.1)
    
    def test_invalid_ent_coef(self):
        """Test invalid entropy coefficient validation."""
        with pytest.raises(ValueError, match="ent_coef must be 'auto' or a float"):
            SACConfig(ent_coef='invalid')
        
        with pytest.raises(ValueError, match="ent_coef must be non-negative"):
            SACConfig(ent_coef=-0.1)
    
    def test_invalid_batch_size(self):
        """Test invalid batch size validation."""
        with pytest.raises(ValueError, match="batch_size must be positive"):
            SACConfig(batch_size=0)
        
        with pytest.raises(ValueError, match="batch_size must be positive"):
            SACConfig(batch_size=-1)
    
    def test_invalid_buffer_size(self):
        """Test invalid buffer size validation."""
        with pytest.raises(ValueError, match="buffer_size must be positive"):
            SACConfig(buffer_size=0)
    
    def test_invalid_learning_starts(self):
        """Test invalid learning starts validation."""
        with pytest.raises(ValueError, match="learning_starts must be non-negative"):
            SACConfig(learning_starts=-1)
    
    def test_invalid_net_arch(self):
        """Test invalid network architecture validation."""
        with pytest.raises(ValueError, match="net_arch cannot be empty"):
            SACConfig(net_arch=[])
        
        with pytest.raises(ValueError, match="All network architecture values must be positive"):
            SACConfig(net_arch=[256, 0, 128])


class TestTrainingConfig:
    """Test training configuration validation."""
    
    def test_default_values(self):
        """Test default training configuration values."""
        config = TrainingConfig()
        assert config.total_timesteps == 500000
        assert config.warmup_steps == 10000
        assert config.eval_frequency == 10000
        assert config.save_frequency == 50000
        assert config.log_frequency == 1000
        assert config.n_eval_episodes == 10
    
    def test_valid_configuration(self):
        """Test valid training configuration."""
        config = TrainingConfig(
            total_timesteps=100000,
            warmup_steps=5000,
            eval_frequency=5000,
            save_frequency=25000,
            log_frequency=500,
            n_eval_episodes=5
        )
        # Should not raise any exceptions
        config.validate()
    
    def test_invalid_total_timesteps(self):
        """Test invalid total timesteps validation."""
        with pytest.raises(ValueError, match="total_timesteps must be positive"):
            TrainingConfig(total_timesteps=0)
    
    def test_invalid_warmup_steps(self):
        """Test invalid warmup steps validation."""
        with pytest.raises(ValueError, match="warmup_steps must be non-negative"):
            TrainingConfig(warmup_steps=-1)
    
    def test_warmup_steps_too_large(self):
        """Test warmup steps larger than total timesteps."""
        with pytest.raises(ValueError, match="warmup_steps must be less than total_timesteps"):
            TrainingConfig(total_timesteps=10000, warmup_steps=15000)
    
    def test_invalid_frequencies(self):
        """Test invalid frequency validation."""
        with pytest.raises(ValueError, match="eval_frequency must be positive"):
            TrainingConfig(eval_frequency=0)
        
        with pytest.raises(ValueError, match="save_frequency must be positive"):
            TrainingConfig(save_frequency=0)
        
        with pytest.raises(ValueError, match="log_frequency must be positive"):
            TrainingConfig(log_frequency=0)
    
    def test_invalid_n_eval_episodes(self):
        """Test invalid number of evaluation episodes."""
        with pytest.raises(ValueError, match="n_eval_episodes must be positive"):
            TrainingConfig(n_eval_episodes=0)


class TestEnvironmentConfig:
    """Test environment configuration validation."""
    
    def test_default_values(self):
        """Test default environment configuration values."""
        config = EnvironmentConfig()
        assert config.competition_id == "franka-ml-hiring"
        assert config.normalize_observations is True
        assert config.reward_shaping is False
    
    def test_valid_configuration(self):
        """Test valid environment configuration."""
        config = EnvironmentConfig(
            competition_id="test-competition",
            normalize_observations=False,
            reward_shaping=True
        )
        # Should not raise any exceptions
        config.validate()
    
    def test_invalid_competition_id(self):
        """Test invalid competition ID validation."""
        with pytest.raises(ValueError, match="competition_id must be a non-empty string"):
            EnvironmentConfig(competition_id="")
        
        with pytest.raises(ValueError, match="competition_id must be a non-empty string"):
            EnvironmentConfig(competition_id=None)
    
    def test_invalid_boolean_fields(self):
        """Test invalid boolean field validation."""
        with pytest.raises(ValueError, match="normalize_observations must be a boolean"):
            EnvironmentConfig(normalize_observations="true")
        
        with pytest.raises(ValueError, match="reward_shaping must be a boolean"):
            EnvironmentConfig(reward_shaping="false")


class TestExperimentConfig:
    """Test experiment configuration."""
    
    def test_default_values(self):
        """Test default experiment configuration values."""
        config = ExperimentConfig()
        assert isinstance(config.sac, SACConfig)
        assert isinstance(config.training, TrainingConfig)
        assert isinstance(config.environment, EnvironmentConfig)
        assert config.model_save_path == "models/sac_franka_golf"
        assert config.log_dir == "logs/"
    
    def test_to_dict(self):
        """Test configuration to dictionary conversion."""
        config = ExperimentConfig()
        config_dict = config.to_dict()
        
        expected_keys = [
            'learning_rate', 'gamma', 'tau', 'ent_coef', 'net_arch',
            'batch_size', 'buffer_size', 'learning_starts', 'train_freq',
            'gradient_steps', 'target_update_interval'
        ]
        
        for key in expected_keys:
            assert key in config_dict
    
    def test_from_dict(self):
        """Test configuration creation from dictionary."""
        config_dict = {
            'sac': {
                'learning_rate': 1e-3,
                'gamma': 0.95,
                'batch_size': 128
            },
            'training': {
                'total_timesteps': 100000,
                'warmup_steps': 5000
            },
            'environment': {
                'competition_id': 'test-competition'
            },
            'model_save_path': 'test/models',
            'log_dir': 'test/logs'
        }
        
        config = ExperimentConfig.from_dict(config_dict)
        
        assert config.sac.learning_rate == 1e-3
        assert config.sac.gamma == 0.95
        assert config.sac.batch_size == 128
        assert config.training.total_timesteps == 100000
        assert config.training.warmup_steps == 5000
        assert config.environment.competition_id == 'test-competition'
        assert config.model_save_path == 'test/models'
        assert config.log_dir == 'test/logs'
    
    def test_invalid_paths(self):
        """Test invalid path validation."""
        with pytest.raises(ValueError, match="model_save_path cannot be empty"):
            ExperimentConfig(model_save_path="")
        
        with pytest.raises(ValueError, match="log_dir cannot be empty"):
            ExperimentConfig(log_dir="")
    
    def test_save_to_file_json(self):
        """Test saving configuration to JSON file."""
        config = ExperimentConfig()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            config.save_to_file(temp_path)
            
            # Verify file was created and contains valid JSON
            with open(temp_path, 'r') as f:
                loaded_data = json.load(f)
            
            assert 'sac' in loaded_data
            assert 'training' in loaded_data
            assert 'environment' in loaded_data
            assert loaded_data['sac']['learning_rate'] == 3e-4
        finally:
            os.unlink(temp_path)
    
    def test_save_to_file_yaml(self):
        """Test saving configuration to YAML file."""
        config = ExperimentConfig()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            config.save_to_file(temp_path)
            
            # Verify file was created and contains valid YAML
            with open(temp_path, 'r') as f:
                loaded_data = yaml.safe_load(f)
            
            assert 'sac' in loaded_data
            assert 'training' in loaded_data
            assert 'environment' in loaded_data
            assert loaded_data['sac']['learning_rate'] == 3e-4
        finally:
            os.unlink(temp_path)


class TestConfigurationLoading:
    """Test configuration loading from files and environment."""
    
    def test_load_config_from_json_file(self):
        """Test loading configuration from JSON file."""
        config_data = {
            'sac': {
                'learning_rate': 1e-3,
                'batch_size': 128
            },
            'training': {
                'total_timesteps': 100000
            },
            'model_save_path': 'test/models'
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = load_config_from_file(temp_path)
            
            assert config.sac.learning_rate == 1e-3
            assert config.sac.batch_size == 128
            assert config.training.total_timesteps == 100000
            assert config.model_save_path == 'test/models'
        finally:
            os.unlink(temp_path)
    
    def test_load_config_from_yaml_file(self):
        """Test loading configuration from YAML file."""
        config_data = {
            'sac': {
                'learning_rate': 1e-3,
                'batch_size': 128
            },
            'training': {
                'total_timesteps': 100000
            },
            'model_save_path': 'test/models'
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = load_config_from_file(temp_path)
            
            assert config.sac.learning_rate == 1e-3
            assert config.sac.batch_size == 128
            assert config.training.total_timesteps == 100000
            assert config.model_save_path == 'test/models'
        finally:
            os.unlink(temp_path)
    
    def test_load_config_file_not_found(self):
        """Test loading configuration from non-existent file."""
        with pytest.raises(FileNotFoundError):
            load_config_from_file('non_existent_file.json')
    
    def test_load_config_from_env(self):
        """Test loading configuration from environment variables."""
        env_vars = {
            'SAC_LEARNING_RATE': '1e-3',
            'SAC_GAMMA': '0.95',
            'SAC_BATCH_SIZE': '128',
            'SAC_ENT_COEF': '0.2',
            'SAC_NET_ARCH': '128,64',
            'TRAINING_TOTAL_TIMESTEPS': '100000',
            'TRAINING_WARMUP_STEPS': '5000',
            'ENV_COMPETITION_ID': 'test-competition',
            'ENV_NORMALIZE_OBSERVATIONS': 'false',
            'MODEL_SAVE_PATH': 'test/models',
            'LOG_DIR': 'test/logs'
        }
        
        with patch.dict(os.environ, env_vars):
            env_config = load_config_from_env()
            
            assert env_config['sac']['learning_rate'] == 1e-3
            assert env_config['sac']['gamma'] == 0.95
            assert env_config['sac']['batch_size'] == 128
            assert env_config['sac']['ent_coef'] == 0.2
            assert env_config['sac']['net_arch'] == [128, 64]
            assert env_config['training']['total_timesteps'] == 100000
            assert env_config['training']['warmup_steps'] == 5000
            assert env_config['environment']['competition_id'] == 'test-competition'
            assert env_config['environment']['normalize_observations'] is False
            assert env_config['model_save_path'] == 'test/models'
            assert env_config['log_dir'] == 'test/logs'
    
    def test_merge_configs(self):
        """Test configuration merging."""
        base_config = {
            'sac': {
                'learning_rate': 3e-4,
                'gamma': 0.99,
                'batch_size': 256
            },
            'training': {
                'total_timesteps': 500000
            },
            'model_save_path': 'models/default'
        }
        
        override_config = {
            'sac': {
                'learning_rate': 1e-3,
                'batch_size': 128
            },
            'training': {
                'total_timesteps': 100000,
                'warmup_steps': 5000
            },
            'log_dir': 'test/logs'
        }
        
        merged = merge_configs(base_config, override_config)
        
        # Check merged values
        assert merged['sac']['learning_rate'] == 1e-3  # Overridden
        assert merged['sac']['gamma'] == 0.99  # From base
        assert merged['sac']['batch_size'] == 128  # Overridden
        assert merged['training']['total_timesteps'] == 100000  # Overridden
        assert merged['training']['warmup_steps'] == 5000  # New from override
        assert merged['model_save_path'] == 'models/default'  # From base
        assert merged['log_dir'] == 'test/logs'  # New from override
    
    def test_get_config_default(self):
        """Test getting default configuration."""
        config = get_config()
        
        assert isinstance(config, ExperimentConfig)
        assert config.sac.learning_rate == 3e-4
        assert config.training.total_timesteps == 500000
        assert config.environment.competition_id == "franka-ml-hiring"
    
    def test_get_config_with_file(self):
        """Test getting configuration with file override."""
        config_data = {
            'sac': {
                'learning_rate': 1e-3,
                'batch_size': 128
            },
            'training': {
                'total_timesteps': 100000
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = get_config(config_file=temp_path, use_env=False)
            
            assert config.sac.learning_rate == 1e-3
            assert config.sac.batch_size == 128
            assert config.training.total_timesteps == 100000
            # Default values should still be present
            assert config.sac.gamma == 0.99
            assert config.environment.competition_id == "franka-ml-hiring"
        finally:
            os.unlink(temp_path)
    
    def test_get_config_with_env(self):
        """Test getting configuration with environment variable override."""
        env_vars = {
            'SAC_LEARNING_RATE': '1e-3',
            'TRAINING_TOTAL_TIMESTEPS': '100000'
        }
        
        with patch.dict(os.environ, env_vars):
            config = get_config(use_env=True)
            
            assert config.sac.learning_rate == 1e-3
            assert config.training.total_timesteps == 100000
            # Default values should still be present
            assert config.sac.gamma == 0.99
            assert config.environment.competition_id == "franka-ml-hiring"
    
    def test_get_default_config(self):
        """Test getting default configuration."""
        config = get_default_config()
        
        assert isinstance(config, ExperimentConfig)
        assert config.sac.learning_rate == 3e-4
        assert config.training.total_timesteps == 500000
        assert config.environment.competition_id == "franka-ml-hiring"


if __name__ == "__main__":
    pytest.main([__file__])