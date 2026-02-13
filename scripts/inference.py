#!/usr/bin/env python3
"""Run inference with a trained LoRA adapter.

Loads a base model, applies a saved adapter, and generates text.
Supports toggling adapters on/off to compare base vs. adapted outputs.

Usage:
    python scripts/inference.py --config config/default.yaml --prompt "Once upon a time"
    python scripts/inference.py --model facebook/opt-125m --adapter ./adapter_weights --prompt "Hello"
    python scripts/inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters import load_adapter
from src.models import load_base_model
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_text(
    model: torch.nn.Module,
    tokenizer: object,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> str:
    """Generate text from a prompt using the model.

    Args:
        model: Language model (with or without adapter).
        tokenizer: Tokenizer for encoding/decoding.
        prompt: Input text prompt.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (lower = more deterministic).
        do_sample: Whether to use sampling (vs. greedy decoding).

    Returns:
        Generated text string.
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (alternative to --model/--adapter flags)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name or path (overrides config)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Path to saved adapter weights (overrides config)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--compare-base",
        action="store_true",
        help="Also generate with adapter disabled for comparison",
    )
    args = parser.parse_args()

    # Resolve model and adapter paths from config or CLI
    if args.config:
        config = load_config(args.config)
        model_name = args.model or config["model"]["name_or_path"]
        adapter_path = args.adapter or config["adapter_io"]["save_dir"]
        torch_dtype = config["model"].get("torch_dtype", "float32")
        device_map = config["model"].get("device_map")
    else:
        model_name = args.model or "facebook/opt-125m"
        adapter_path = args.adapter
        torch_dtype = "float32"
        device_map = None

    # Load base model
    logger.info("Loading base model: %s", model_name)
    model, tokenizer = load_base_model(
        model_name_or_path=model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )

    # Generate with base model if comparison requested
    if args.compare_base:
        logger.info("Generating with BASE model (no adapter)...")
        base_output = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print("\n--- Base Model Output ---")
        print(base_output)

    # Load adapter if provided
    if adapter_path:
        logger.info("Loading adapter from: %s", adapter_path)
        model = load_adapter(model, adapter_path)

        logger.info("Generating with ADAPTER...")
        adapter_output = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print("\n--- Adapter Output ---")
        print(adapter_output)

        # Demonstrate enable/disable
        if args.compare_base:
            logger.info("Disabling adapter for comparison...")
            model.disable_adapters()
            disabled_output = generate_text(
                model, tokenizer, args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            print("\n--- Adapter Disabled Output ---")
            print(disabled_output)

            model.enable_adapters()
            logger.info("Adapter re-enabled.")
    else:
        logger.info("No adapter path specified. Generating with base model only.")
        output = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print("\n--- Output ---")
        print(output)


if __name__ == "__main__":
    main()
