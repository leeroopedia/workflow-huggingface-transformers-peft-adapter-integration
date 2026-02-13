"""Base model loading with optional quantization support.

Handles loading pretrained models from HuggingFace Hub,
including optional 4-bit quantization for QLoRA workflows.
"""

import logging
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_base_model(
    model_name_or_path: str,
    torch_dtype: str = "float32",
    device_map: str | None = None,
    quantization_config: dict[str, Any] | None = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a pretrained causal language model and its tokenizer.

    Args:
        model_name_or_path: HuggingFace Hub model ID or local path.
        torch_dtype: Data type for model weights ("float32", "float16", "bfloat16").
        device_map: Device placement strategy (None, "auto", "cpu", "cuda").
        quantization_config: Optional quantization settings for QLoRA.
            If provided, should contain keys like "load_in_4bit", "bnb_4bit_quant_type", etc.

    Returns:
        Tuple of (model, tokenizer).
    """
    dtype = DTYPE_MAP.get(torch_dtype, torch.float32)
    logger.info("Loading model '%s' with dtype=%s...", model_name_or_path, dtype)

    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
    }

    if device_map is not None:
        model_kwargs["device_map"] = device_map

    if quantization_config is not None and quantization_config.get("enabled", False):
        logger.info("Quantization enabled: configuring BitsAndBytesConfig")
        compute_dtype = DTYPE_MAP.get(
            quantization_config.get("bnb_4bit_compute_dtype", "bfloat16"),
            torch.bfloat16,
        )
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=quantization_config.get("load_in_4bit", True),
            bnb_4bit_quant_type=quantization_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quantization_config.get(
                "bnb_4bit_use_double_quant", True
            ),
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = device_map or "auto"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, **model_kwargs
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        "Model loaded: %s (%.1fM parameters)",
        model.__class__.__name__,
        param_count / 1e6,
    )

    return model, tokenizer
