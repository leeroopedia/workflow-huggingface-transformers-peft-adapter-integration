# PEFT Adapter Integration for HuggingFace Transformers

> End-to-end workflow for adding, training, and managing LoRA adapters on pretrained language models using Parameter-Efficient Fine-Tuning (PEFT).

## Overview

### What is this?

This project provides a complete workflow for fine-tuning large language models using LoRA (Low-Rank Adaptation) adapters. Instead of updating all model parameters during fine-tuning, LoRA injects small trainable matrices into specific layers, reducing trainable parameters to less than 1% of the total. This means you can customize a model for your task while using a fraction of the compute and storage that full fine-tuning requires.

### Why use this?

Full fine-tuning of large language models requires storing a complete copy of the model weights for each task — often tens of gigabytes per variant. PEFT adapters solve this by training and saving only the small adapter weights (typically a few MB), while the shared base model stays frozen. This enables:

- Fine-tuning on consumer GPUs that can't hold full model gradients
- Storing dozens of task-specific adapters without duplicating the base model
- Swapping between task-specific behaviors at inference time without reloading

### When to use this?

Use this workflow when you need to:

- Adapt a pretrained model to a specific task or domain with limited compute
- Maintain multiple task-specific variants of the same base model
- Fine-tune on a single GPU where full fine-tuning would run out of memory
- Combine with quantization (QLoRA) for maximum memory efficiency

**Example use cases:**
- Fine-tuning a language model on domain-specific text (legal, medical, code)
- Adding instruction-following capabilities to a base model
- Creating a sentiment-tuned model from a general-purpose LLM
- Training task-specific adapters for multi-task deployment

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.4+ (with CUDA for GPU training, or CPU for small models)
- ~2 GB disk space for the default model (OPT-125M)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-transformers-peft-adapter-integration.git
cd workflow-huggingface-transformers-peft-adapter-integration
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train an adapter with default settings (OPT-125M on IMDB subset)
python scripts/train.py --config config/default.yaml

# Run inference with the trained adapter
python scripts/inference.py --config config/default.yaml --prompt "This movie was"

# Evaluate the adapter
python scripts/evaluate.py --config config/default.yaml
```

---

## Project Structure

```
workflow-huggingface-transformers-peft-adapter-integration/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading and tokenization
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py             # Base model loading (with optional quantization)
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── config.py             # LoRA configuration creation
│   │   └── manager.py            # Adapter inject / save / load operations
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Trainer setup and training loop
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading and overrides
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── inference.py              # Text generation with adapter
│   └── evaluate.py               # Evaluation (loss and perplexity)
└── tests/
    ├── test_adapter_config.py    # LoRA config unit tests
    └── test_config_loading.py    # Config loading unit tests
```

**Why this structure?** The code is organized by responsibility following ML training workflow conventions. `src/` separates data handling, model loading, adapter management, and training into independent modules. `scripts/` provides clear entry points for each stage of the workflow. `config/` externalizes all hyperparameters so experiments can be configured without code changes.

---

## Configuration

All parameters are defined in `config/default.yaml`. Override any value from the command line:

```bash
python scripts/train.py --config config/default.yaml \
    --override adapter.r=16 adapter.lora_alpha=32 training.learning_rate=1e-4
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name_or_path` | HuggingFace model ID or local path | `facebook/opt-125m` |
| `adapter.r` | LoRA rank (adapter size) | `8` |
| `adapter.lora_alpha` | LoRA scaling factor | `16` |
| `adapter.target_modules` | Layers to apply LoRA to | `["q_proj", "v_proj"]` |
| `adapter.lora_dropout` | Dropout on adapter layers | `0.05` |
| `training.learning_rate` | Optimizer learning rate | `3e-4` |
| `training.num_train_epochs` | Number of training epochs | `3` |
| `training.per_device_train_batch_size` | Batch size per GPU | `8` |
| `dataset.name` | HuggingFace dataset name | `imdb` |
| `dataset.max_length` | Max sequence length | `512` |
| `quantization.enabled` | Enable 4-bit QLoRA | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps, matching the PEFT adapter lifecycle:

**1. Load Base Model** — Load a pretrained model from HuggingFace Hub. Optionally enable 4-bit quantization for QLoRA.

**2. Configure LoRA Adapter** — Define adapter hyperparameters: rank, scaling factor, target modules, and dropout.

**3. Inject Adapter** — Call `model.add_adapter()` to inject trainable LoRA matrices into the specified layers. Base model weights are frozen.

**4. Train Adapter** — Use the HuggingFace Trainer to fine-tune only the adapter parameters on your dataset.

**5. Save Adapter Weights** — Save the trained adapter (~MB) separately from the base model (~GB). Only `adapter_model.safetensors` and `adapter_config.json` are written.

**6. Load Adapter for Inference** — Load the base model, attach the saved adapter, and generate text. Adapters can be enabled/disabled at runtime.

### QLoRA (Quantized LoRA)

To train with a 4-bit quantized base model, enable quantization in the config:

```bash
python scripts/train.py --config config/default.yaml \
    --override quantization.enabled=true model.device_map=auto
```

This requires a CUDA GPU and the `bitsandbytes` library.

### Inference with Adapter Comparison

Compare outputs with and without the adapter:

```bash
python scripts/inference.py \
    --model facebook/opt-125m \
    --adapter ./adapter_weights \
    --prompt "The scientific evidence suggests" \
    --compare-base
```

### Multi-Adapter Support

The underlying API supports multiple named adapters on a single model. After loading, switch between them:

```python
from src.models import load_base_model
from src.adapters import load_adapter

model, tokenizer = load_base_model("facebook/opt-125m")
model = load_adapter(model, "./adapter_task_a", adapter_name="task_a")
model = load_adapter(model, "./adapter_task_b", adapter_name="task_b")

model.set_adapter("task_a")   # Use task A adapter
model.set_adapter("task_b")   # Switch to task B
model.disable_adapters()       # Use base model only
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Modules include docstrings with Args/Returns documentation.

---

## References

- [HuggingFace Transformers](https://github.com/huggingface/transformers) — Base model and Trainer API
- [PEFT Library](https://github.com/huggingface/peft) — Parameter-Efficient Fine-Tuning methods
- [LoRA Paper](https://arxiv.org/abs/2106.09685) — "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — "QLoRA: Efficient Finetuning of Quantized Language Models" (Dettmers et al., 2023)
- [PEFT Documentation](https://huggingface.co/docs/peft) — Official PEFT usage guide

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
