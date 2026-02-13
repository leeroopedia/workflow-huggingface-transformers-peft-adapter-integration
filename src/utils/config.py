"""Configuration loading and merging.

Reads YAML configuration files and supports overriding
individual values via command-line arguments.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", path)
    return config


def override_config(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dot-notation overrides to a config dictionary.

    Each override should be in the format "section.key=value".
    Values are parsed as YAML to support typed values.

    Args:
        config: Base configuration dictionary.
        overrides: List of "section.key=value" strings.

    Returns:
        Updated configuration dictionary.

    Example:
        >>> override_config(config, ["adapter.r=16", "training.learning_rate=1e-4"])
    """
    for override in overrides:
        if "=" not in override:
            logger.warning("Skipping invalid override (no '='): %s", override)
            continue

        key_path, value_str = override.split("=", 1)
        keys = key_path.split(".")

        # Parse value as YAML to handle types (int, float, bool, null, etc.)
        value = yaml.safe_load(value_str)

        # Navigate to the nested dict and set the value
        d = config
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

        logger.debug("Override: %s = %s (%s)", key_path, value, type(value).__name__)

    return config
