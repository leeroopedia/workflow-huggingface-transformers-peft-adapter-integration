#!/usr/bin/env python3
"""Train a LoRA adapter on a pretrained language model.

This is the main entry point for the PEFT adapter training workflow.
It loads a base model, injects a LoRA adapter, trains on a dataset,
and saves the adapter weights.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --override adapter.r=16
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters import create_lora_config, inject_adapter, save_adapter
from src.data import load_and_prepare_dataset
from src.models import load_base_model
from src.training import create_trainer, train_adapter
from src.utils import load_config
from src.utils.config import override_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Config overrides in dot notation (e.g., adapter.r=16 training.learning_rate=1e-4)",
    )
    args = parser.parse_args()

    # Load and merge configuration
    config = load_config(args.config)
    if args.override:
        config = override_config(config, args.override)

    model_cfg = config["model"]
    adapter_cfg = config["adapter"]
    training_cfg = config["training"]
    dataset_cfg = config["dataset"]
    io_cfg = config["adapter_io"]
    quant_cfg = config.get("quantization")

    # Step 1: Load base model
    logger.info("=" * 60)
    logger.info("Step 1/5: Loading base model")
    logger.info("=" * 60)
    model, tokenizer = load_base_model(
        model_name_or_path=model_cfg["name_or_path"],
        torch_dtype=model_cfg.get("torch_dtype", "float32"),
        device_map=model_cfg.get("device_map"),
        quantization_config=quant_cfg,
    )

    # Step 2: Configure LoRA adapter
    logger.info("=" * 60)
    logger.info("Step 2/5: Configuring LoRA adapter")
    logger.info("=" * 60)
    lora_config = create_lora_config(
        r=adapter_cfg.get("r", 8),
        lora_alpha=adapter_cfg.get("lora_alpha", 16),
        target_modules=adapter_cfg.get("target_modules"),
        lora_dropout=adapter_cfg.get("lora_dropout", 0.05),
        bias=adapter_cfg.get("bias", "none"),
        task_type=adapter_cfg.get("task_type", "CAUSAL_LM"),
        modules_to_save=adapter_cfg.get("modules_to_save"),
    )

    # Step 3: Inject adapter into model
    logger.info("=" * 60)
    logger.info("Step 3/5: Injecting adapter into model")
    logger.info("=" * 60)
    model = inject_adapter(
        model,
        lora_config,
        adapter_name=io_cfg.get("adapter_name", "default"),
    )

    # Step 4: Load dataset and train
    logger.info("=" * 60)
    logger.info("Step 4/5: Training adapter")
    logger.info("=" * 60)
    train_dataset, eval_dataset = load_and_prepare_dataset(
        dataset_name=dataset_cfg["name"],
        tokenizer=tokenizer,
        text_column=dataset_cfg.get("text_column", "text"),
        max_length=dataset_cfg.get("max_length", 512),
        train_split=dataset_cfg.get("train_split", "train"),
        eval_split=dataset_cfg.get("eval_split", "test"),
    )

    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        training_config=training_cfg,
    )

    metrics = train_adapter(trainer)

    # Step 5: Save adapter weights
    logger.info("=" * 60)
    logger.info("Step 5/5: Saving adapter weights")
    logger.info("=" * 60)
    save_path = save_adapter(
        model=model,
        save_directory=io_cfg.get("save_dir", "./adapter_weights"),
        adapter_name=io_cfg.get("adapter_name", "default"),
    )

    logger.info("=" * 60)
    logger.info("Training pipeline complete!")
    logger.info("  Final loss: %.4f", metrics.get("train_loss", float("nan")))
    logger.info("  Adapter saved to: %s", save_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
