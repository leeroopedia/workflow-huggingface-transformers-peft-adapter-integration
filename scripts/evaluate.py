#!/usr/bin/env python3
"""Evaluate a trained LoRA adapter on a dataset.

Loads a base model with a saved adapter and runs evaluation
to compute loss and perplexity metrics.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --model facebook/opt-125m --adapter ./adapter_weights
    python scripts/evaluate.py --help
"""

import argparse
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters import load_adapter
from src.data import load_and_prepare_dataset
from src.models import load_base_model
from src.utils import load_config
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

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
        default=None,
        help="Path to YAML config file",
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
        "--dataset",
        type=str,
        default=None,
        help="Dataset name (overrides config)",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default=None,
        help="Evaluation split (overrides config)",
    )
    args = parser.parse_args()

    # Resolve configuration
    if args.config:
        config = load_config(args.config)
        model_name = args.model or config["model"]["name_or_path"]
        adapter_path = args.adapter or config["adapter_io"]["save_dir"]
        dataset_name = args.dataset or config["dataset"]["name"]
        eval_split = args.eval_split or config["dataset"].get("eval_split", "test[:200]")
        text_column = config["dataset"].get("text_column", "text")
        max_length = config["dataset"].get("max_length", 512)
        torch_dtype = config["model"].get("torch_dtype", "float32")
        device_map = config["model"].get("device_map")
    else:
        model_name = args.model or "facebook/opt-125m"
        adapter_path = args.adapter
        dataset_name = args.dataset or "imdb"
        eval_split = args.eval_split or "test[:200]"
        text_column = "text"
        max_length = 512
        torch_dtype = "float32"
        device_map = None

    # Load model
    logger.info("Loading model: %s", model_name)
    model, tokenizer = load_base_model(
        model_name_or_path=model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )

    # Load adapter
    if adapter_path and Path(adapter_path).exists():
        logger.info("Loading adapter from: %s", adapter_path)
        model = load_adapter(model, adapter_path)
    else:
        logger.info("No adapter loaded, evaluating base model")

    # Prepare dataset
    logger.info("Preparing evaluation dataset...")
    _, eval_dataset = load_and_prepare_dataset(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        text_column=text_column,
        max_length=max_length,
        train_split=eval_split,  # Use eval_split for both to avoid loading train
        eval_split=eval_split,
    )

    # Run evaluation
    eval_args = TrainingArguments(
        output_dir="/tmp/eval_output",
        per_device_eval_batch_size=8,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    logger.info("Running evaluation...")
    metrics = trainer.evaluate()

    eval_loss = metrics.get("eval_loss", float("nan"))
    perplexity = math.exp(eval_loss) if eval_loss < 100 else float("inf")

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"  Loss:       {eval_loss:.4f}")
    print(f"  Perplexity: {perplexity:.2f}")
    print(f"  Samples:    {metrics.get('eval_samples', 'N/A')}")
    print("=" * 50)


if __name__ == "__main__":
    main()
