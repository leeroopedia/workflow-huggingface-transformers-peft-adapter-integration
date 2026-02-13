"""LoRA adapter configuration.

Creates and validates LoraConfig objects that define
the structure of the adapter layers.
"""

import logging

from peft import LoraConfig, TaskType

logger = logging.getLogger(__name__)

TASK_TYPE_MAP = {
    "CAUSAL_LM": TaskType.CAUSAL_LM,
    "SEQ_CLS": TaskType.SEQ_CLS,
    "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
    "TOKEN_CLS": TaskType.TOKEN_CLS,
}


def create_lora_config(
    r: int = 8,
    lora_alpha: int = 16,
    target_modules: list[str] | None = None,
    lora_dropout: float = 0.05,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
    modules_to_save: list[str] | None = None,
) -> LoraConfig:
    """Create a LoRA configuration for adapter injection.

    Args:
        r: Rank of the low-rank adaptation matrices. Higher rank captures
            more complex adaptations but uses more parameters.
        lora_alpha: Scaling factor for the adapter. Typically set to 2x the rank.
        target_modules: List of module names to apply LoRA to (e.g., ["q_proj", "v_proj"]).
            If None, PEFT auto-detects suitable modules.
        lora_dropout: Dropout probability applied to LoRA layers during training.
        bias: Bias training strategy: "none", "all", or "lora_only".
        task_type: The task type for the model (e.g., "CAUSAL_LM").
        modules_to_save: Additional modules whose full weights should be saved
            alongside the adapter (e.g., ["lm_head"]).

    Returns:
        Configured LoraConfig instance ready for injection.
    """
    resolved_task_type = TASK_TYPE_MAP.get(task_type)
    if resolved_task_type is None:
        raise ValueError(
            f"Unknown task_type '{task_type}'. "
            f"Choose from: {list(TASK_TYPE_MAP.keys())}"
        )

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type=resolved_task_type,
        modules_to_save=modules_to_save,
    )

    trainable_params = r * 2  # approximate per-module parameter count factor
    logger.info(
        "LoRA config: r=%d, alpha=%d, targets=%s, dropout=%.2f "
        "(~%dx fewer params per adapted layer)",
        r,
        lora_alpha,
        target_modules or "auto",
        lora_dropout,
        trainable_params,
    )

    return config
