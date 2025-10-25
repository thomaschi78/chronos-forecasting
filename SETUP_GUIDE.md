# Chronos-2 Setup Guide for macOS

This guide will help you set up Chronos-2 in a clean virtual environment on your Mac.

## Prerequisites

- macOS (Intel or Apple Silicon)
- Python 3.10 or higher
- Command line access

## Quick Start

### 1. Run the setup script

```bash
./setup_chronos_env.sh
```

This script will:
- Create a new virtual environment named `chronos2-env`
- Install all required dependencies
- Install Chronos-2 from source
- Verify the installation

**Estimated time:** 5-10 minutes (depending on your internet connection)

### 2. Activate the environment

```bash
source chronos2-env/bin/activate
```

### 3. Test the installation

Run the quick test script:

```bash
python quick_test_chronos2.py
```

This will verify that Chronos-2 is working correctly by running several basic tests.

## Alternative: Manual Setup

If you prefer to set up manually or need to customize the installation:

```bash
# Create virtual environment
python3 -m venv chronos2-env

# Activate it
source chronos2-env/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install PyTorch
pip install torch torchvision torchaudio

# Install Chronos-2 and dependencies
pip install -e .

# Install test dependencies (optional)
pip install pytest pandas pyarrow fev datasets matplotlib jupyter
```

## Running Tests

### Quick Test
```bash
python quick_test_chronos2.py
```

### Full Test Suite
```bash
# Run all Chronos-2 tests
pytest test/test_chronos2.py -v

# Run a specific test
pytest test/test_chronos2.py::test_when_input_is_valid_then_pipeline_can_predict -v

# Run with coverage
pytest test/test_chronos2.py --cov=chronos --cov-report=html
```

### Interactive Notebook
```bash
jupyter notebook notebooks/chronos-2-quickstart.ipynb
```

## Device Selection

### CPU (Default)
```python
from chronos import Chronos2Pipeline

pipeline = Chronos2Pipeline.from_pretrained(
    "s3://autogluon/chronos-2",
    device_map="cpu"
)
```

### GPU (CUDA)
```python
pipeline = Chronos2Pipeline.from_pretrained(
    "s3://autogluon/chronos-2",
    device_map="cuda"
)
```

### Apple Silicon (MPS)
```python
pipeline = Chronos2Pipeline.from_pretrained(
    "s3://autogluon/chronos-2",
    device_map="mps"
)
```

## Troubleshooting

### Issue: Architecture mismatch errors
**Symptom:** `mach-o file, but is an incompatible architecture (have 'arm64', need 'x86_64')`

**Solution:** This usually happens when mixing packages from different Python installations. Use the setup script to create a clean environment.

### Issue: NumPy compatibility warnings
**Symptom:** `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`

**Solution:** The setup script installs compatible versions. If you see this, recreate the environment:
```bash
rm -rf chronos2-env
./setup_chronos_env.sh
```

### Issue: Missing dependencies
**Symptom:** `ModuleNotFoundError: No module named 'chronos'`

**Solution:** Make sure you've activated the environment:
```bash
source chronos2-env/bin/activate
```

### Issue: Model download fails
**Symptom:** Cannot download from S3

**Solution:** The dummy model in `test/dummy-chronos2-model` can be used for testing without downloading. For the full model, ensure you have internet connectivity and AWS credentials configured if needed.

## Deactivating the Environment

When you're done working with Chronos-2:

```bash
deactivate
```

## Updating Chronos-2

To update to the latest version:

```bash
source chronos2-env/bin/activate
git pull
pip install -e . --upgrade
```

## Uninstalling

To completely remove the environment:

```bash
deactivate  # if currently activated
rm -rf chronos2-env
```

## Getting Help

- **Documentation:** [Chronos-2 Paper](https://arxiv.org/abs/2510.15821)
- **Issues:** [GitHub Issues](https://github.com/amazon-science/chronos-forecasting/issues)
- **Examples:** See `notebooks/chronos-2-quickstart.ipynb`

## Next Steps

After setup, check out:
1. **Quickstart Notebook:** `notebooks/chronos-2-quickstart.ipynb`
2. **Test Suite:** Explore `test/test_chronos2.py` for usage examples
3. **README:** Main project README for overview and citations
