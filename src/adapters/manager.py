"""Adapter lifecycle management: inject, save, and load adapters.

Provides functions for the core adapter operations: injecting LoRA
layers into a base model, saving trained adapter weights, and
loading adapters for inference.
"""

import logging
from pathlib import Path

from peft import LoraConfig
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


def inject_adapter(
    model: PreTrainedModel,
    lora_config: LoraConfig,
    adapter_name: str = "default",
) -> PreTrainedModel:
    """Inject a LoRA adapter into the base model.

    Wraps target linear layers with trainable low-rank matrices.
    After injection, only adapter parameters have requires_grad=True;
    the base model weights are frozen.

    Args:
        model: The pretrained base model.
        lora_config: LoRA configuration specifying rank, targets, etc.
        adapter_name: Name identifier for the adapter (supports multi-adapter).

    Returns:
        The model with adapter layers injected (modified in-place).
    """
    logger.info("Injecting LoRA adapter '%s' into model...", adapter_name)

    model.add_adapter(lora_config, adapter_name=adapter_name)

    # Report parameter statistics
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable_params / total_params if total_params > 0 else 0.0

    logger.info(
        "Adapter injected: %d trainable / %d total parameters (%.2f%%)",
        trainable_params,
        total_params,
        pct,
    )

    return model


def save_adapter(
    model: PreTrainedModel,
    save_directory: str,
    adapter_name: str = "default",
) -> Path:
    """Save adapter weights and configuration to disk.

    Only saves the adapter matrices and config, not the full base model.
    The output is typically a few MB: adapter_model.safetensors + adapter_config.json.

    Args:
        model: Model with adapter(s) attached.
        save_directory: Directory path to save adapter files to.
        adapter_name: Which adapter to save (if multiple are attached).

    Returns:
        Path to the save directory.
    """
    save_path = Path(save_directory)
    save_path.mkdir(parents=True, exist_ok=True)

    logger.info("Saving adapter '%s' to %s...", adapter_name, save_path)
    model.save_pretrained(
        save_directory,
        safe_serialization=True,
        selected_adapters=[adapter_name],
    )

    saved_files = list(save_path.iterdir())
    logger.info(
        "Adapter saved: %s (%d files)",
        save_path,
        len(saved_files),
    )
    for f in saved_files:
        logger.info("  - %s (%.1f KB)", f.name, f.stat().st_size / 1024)

    return save_path


def load_adapter(
    model: PreTrainedModel,
    adapter_path: str,
    adapter_name: str = "default",
    is_trainable: bool = False,
) -> PreTrainedModel:
    """Load a saved adapter into an existing base model.

    The adapter weights are loaded from disk and injected into the model.
    Multiple adapters can be loaded with different names for inference-time
    switching.

    Args:
        model: Base model to load the adapter into.
        adapter_path: Path to the saved adapter directory or HuggingFace Hub ID.
        adapter_name: Name to assign to the loaded adapter.
        is_trainable: If True, adapter parameters will have requires_grad=True.

    Returns:
        The model with the adapter loaded and activated.
    """
    logger.info(
        "Loading adapter '%s' from %s (trainable=%s)...",
        adapter_name,
        adapter_path,
        is_trainable,
    )

    model.load_adapter(
        adapter_path,
        adapter_name=adapter_name,
        is_trainable=is_trainable,
    )

    logger.info(
        "Adapter loaded. Active adapters: %s",
        model.active_adapters(),
    )

    return model
