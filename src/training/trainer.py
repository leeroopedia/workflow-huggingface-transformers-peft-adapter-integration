"""Adapter training using the HuggingFace Trainer API.

Configures and runs training with only adapter parameters
being updated while base model weights remain frozen.
"""

import logging
from typing import Any

from datasets import Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def create_training_args(config: dict[str, Any]) -> TrainingArguments:
    """Create TrainingArguments from a configuration dictionary.

    Args:
        config: Dictionary with training parameters matching TrainingArguments fields.

    Returns:
        Configured TrainingArguments instance.
    """
    return TrainingArguments(
        output_dir=config.get("output_dir", "./outputs"),
        num_train_epochs=config.get("num_train_epochs", 3),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 8),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 8),
        learning_rate=config.get("learning_rate", 3e-4),
        weight_decay=config.get("weight_decay", 0.01),
        warmup_ratio=config.get("warmup_ratio", 0.03),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        logging_steps=config.get("logging_steps", 10),
        save_strategy=config.get("save_strategy", "epoch"),
        eval_strategy=config.get("eval_strategy", "epoch"),
        fp16=config.get("fp16", False),
        bf16=config.get("bf16", False),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        max_grad_norm=config.get("max_grad_norm", 1.0),
        report_to="none",
    )


def create_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    training_config: dict[str, Any],
) -> Trainer:
    """Set up a Trainer configured for adapter fine-tuning.

    The Trainer automatically detects which parameters are trainable
    (adapter params) and only optimizes those.

    Args:
        model: Model with LoRA adapter injected.
        tokenizer: Tokenizer for data collation.
        train_dataset: Tokenized training dataset.
        eval_dataset: Tokenized evaluation dataset.
        training_config: Dictionary of training hyperparameters.

    Returns:
        Configured Trainer instance ready for .train().
    """
    training_args = create_training_args(training_config)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Trainer configured: %d trainable parameters, %d epochs, lr=%.2e",
        trainable,
        training_args.num_train_epochs,
        training_args.learning_rate,
    )

    return trainer


def train_adapter(trainer: Trainer) -> dict[str, float]:
    """Run adapter training and return metrics.

    Args:
        trainer: Configured Trainer instance.

    Returns:
        Dictionary of training metrics including loss.
    """
    logger.info("Starting adapter training...")
    train_result = trainer.train()

    metrics = train_result.metrics
    logger.info("Training complete. Loss: %.4f", metrics.get("train_loss", float("nan")))

    return metrics
