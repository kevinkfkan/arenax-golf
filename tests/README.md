# Tests

This directory contains all test files for the Franka Golf RL project.

## Test Structure

- `test_config.py` - Tests for configuration management system
- `test_env_wrapper.py` - Tests for the FrankaGolfWrapper environment wrapper
- `test_sac_model.py` - Tests for SAC model initialization and configuration
- `test_training_loop.py` - Tests for training loop with progress monitoring
- `test_wrapper_integration.py` - Integration tests with actual SAI environment

## Running Tests

### Run All Tests
```bash
python run_tests.py
```

### Run Individual Tests
```bash
python tests/test_config.py
python tests/test_sac_model.py
python tests/test_training_loop.py
# etc.
```

### Run with pytest (if installed)
```bash
pytest tests/
```

## Test Coverage

The tests cover:

- ✅ Configuration validation and management
- ✅ Environment wrapper functionality
- ✅ SAC model initialization and configuration
- ✅ Training loop with progress monitoring
- ✅ Model save/load functionality
- ✅ Callback systems
- ✅ Error handling scenarios
- ✅ Integration with SAI environment

## Adding New Tests

When adding new functionality, please add corresponding tests:

1. Create a new `test_*.py` file in this directory
2. Add the path import boilerplate:
   ```python
   import sys
   import os
   sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
   ```
3. Import the modules you want to test
4. Write test functions following the existing patterns
5. Run the tests to ensure they pass

## Test Dependencies

Tests use the following libraries:
- `pytest` (optional, for advanced test running)
- `unittest.mock` (for mocking)
- `tempfile` (for temporary directories in tests)
- `numpy` (for numerical operations)
- `gymnasium` (for environment testing)
- `stable-baselines3` (for RL model testing)