"""Tests for LoRA adapter configuration."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import LoraConfig, TaskType

from src.adapters.config import create_lora_config


def test_create_default_config():
    """Test creating a LoRA config with default parameters."""
    config = create_lora_config()
    assert isinstance(config, LoraConfig)
    assert config.r == 8
    assert config.lora_alpha == 16
    assert config.lora_dropout == 0.05
    assert config.bias == "none"
    assert config.task_type == TaskType.CAUSAL_LM


def test_create_custom_config():
    """Test creating a LoRA config with custom parameters."""
    config = create_lora_config(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.1,
        bias="all",
        task_type="SEQ_CLS",
    )
    assert config.r == 32
    assert config.lora_alpha == 64
    assert config.target_modules == ["q_proj", "k_proj", "v_proj"]
    assert config.lora_dropout == 0.1
    assert config.bias == "all"
    assert config.task_type == TaskType.SEQ_CLS


def test_invalid_task_type():
    """Test that an invalid task type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown task_type"):
        create_lora_config(task_type="INVALID")


def test_modules_to_save():
    """Test that modules_to_save is passed through correctly."""
    config = create_lora_config(modules_to_save=["lm_head"])
    assert config.modules_to_save == ["lm_head"]
