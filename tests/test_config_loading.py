"""Tests for YAML configuration loading and overrides."""

import sys
import tempfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, override_config


@pytest.fixture
def sample_config_file():
    """Create a temporary YAML config file."""
    config = {
        "model": {"name_or_path": "test-model", "torch_dtype": "float32"},
        "adapter": {"r": 8, "lora_alpha": 16},
        "training": {"learning_rate": 3e-4, "num_train_epochs": 3},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        return f.name


def test_load_config(sample_config_file):
    """Test loading a YAML config file."""
    config = load_config(sample_config_file)
    assert config["model"]["name_or_path"] == "test-model"
    assert config["adapter"]["r"] == 8


def test_load_config_missing_file():
    """Test that a missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_override_config():
    """Test applying dot-notation overrides."""
    config = {
        "adapter": {"r": 8, "lora_alpha": 16},
        "training": {"learning_rate": 3e-4},
    }
    updated = override_config(config, ["adapter.r=16", "training.learning_rate=1e-4"])
    assert updated["adapter"]["r"] == 16
    assert updated["training"]["learning_rate"] == 1e-4


def test_override_config_new_key():
    """Test that overrides can create new nested keys."""
    config = {"model": {}}
    updated = override_config(config, ["model.new_key=hello"])
    assert updated["model"]["new_key"] == "hello"
