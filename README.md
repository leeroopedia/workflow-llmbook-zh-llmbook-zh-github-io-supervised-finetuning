# Supervised Fine-Tuning (SFT) for Large Language Models

> Fine-tune a pre-trained language model to follow instructions using template-formatted data with selective loss masking on response tokens only.

## Overview

### What is this?

Supervised fine-tuning (SFT) is the process of adapting a pre-trained language model to follow instructions and produce helpful responses. This workflow takes a base model (like LLaMA) and an instruction-following dataset, then trains the model to generate appropriate outputs given natural language instructions.

### Why use this?

Pre-trained language models can generate fluent text, but they don't know how to follow specific instructions or answer questions helpfully. SFT bridges this gap by training the model on examples of (instruction, response) pairs. The key technique here — **selective loss masking** — ensures the model only learns to generate responses, not to predict the instruction itself, which leads to more effective training.

### When to use this?

Use this workflow when you have:
- A pre-trained causal language model (e.g., LLaMA, Mistral)
- An instruction-following dataset in Alpaca format (instruction/input/output)
- A goal of creating a chat-capable or instruction-following model

**Example use cases:**
- Converting a base LLaMA model into a chat assistant
- Teaching a model to follow domain-specific instructions
- Creating the SFT stage of an RLHF alignment pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- GPU with at least 16 GB VRAM (for 7B models with bf16)
- CUDA 11.8+ (for FlashAttention-2 support)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-llmbook-zh-llmbook-zh-github-io-supervised-finetuning.git
cd workflow-llmbook-zh-llmbook-zh-github-io-supervised-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Using a YAML config file
python scripts/train.py --config config/default.yaml

# Using CLI arguments directly
python scripts/train.py \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --dataset data/example_data.json \
  --output_dir outputs/sft-run \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --learning_rate 2e-5
```

---

## Project Structure

```
workflow-llmbook-zh-llmbook-zh-github-io-supervised-finetuning/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default training hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # SFTDataset: template formatting + loss masking
│   │   └── collator.py           # DataCollator: variable-length batch padding
│   ├── training/
│   │   ├── __init__.py
│   │   ├── arguments.py          # SFTArguments: CLI/config argument definitions
│   │   └── trainer.py            # Training loop orchestration
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── prepare_data.py           # Data validation and sampling
├── data/
│   └── example_data.json         # Small example dataset (5 examples)
├── tests/
│   ├── __init__.py
│   └── test_dataset.py           # Unit tests for dataset and collator
└── .gitignore
```

**Why this structure?** This is a standard ML training project layout. `src/` separates concerns into data handling, training logic, and utilities. `scripts/` provides clear entry points. `config/` externalizes hyperparameters from code. This structure scales naturally as you add evaluation scripts, additional data processors, or experiment configs.

---

## Configuration

Training can be configured via YAML files in `config/` or via CLI arguments. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | — (required) |
| `dataset` | Path to JSON file with instruction data | — (required) |
| `model_max_length` | Maximum sequence length | `2048` |
| `output_dir` | Directory for checkpoints and logs | `outputs/sft-run` |
| `num_train_epochs` | Number of training epochs | `3` |
| `per_device_train_batch_size` | Batch size per GPU | `4` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `8` |
| `learning_rate` | Peak learning rate | `2e-5` |
| `lr_scheduler_type` | Learning rate schedule | `cosine` |
| `warmup_ratio` | Warmup proportion of training | `0.03` |
| `bf16` | Use BF16 mixed precision | `true` |
| `save_only_model` | Save only model weights (not optimizer) | `true` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Data

Your dataset should be a JSON file with Alpaca-style entries:

```json
[
  {
    "instruction": "Give three tips for staying healthy.",
    "input": "",
    "output": "1. Eat a balanced diet..."
  },
  {
    "instruction": "Translate to French.",
    "input": "Hello, how are you?",
    "output": "Bonjour, comment allez-vous?"
  }
]
```

Each entry needs:
- `instruction` (required): The task description
- `input` (optional): Additional context for the task
- `output` (required): The expected response

Validate your data:
```bash
python scripts/prepare_data.py --input your_data.json
```

Create a sample for testing:
```bash
python scripts/prepare_data.py --input your_data.json --sample 100 --output data/sample.json
```

#### 2. Configure Training

Edit `config/default.yaml` or create a new config:

```yaml
model_name_or_path: "meta-llama/Llama-2-7b-hf"
dataset: "data/your_data.json"
output_dir: "outputs/my-sft-run"
num_train_epochs: 3
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
learning_rate: 2.0e-5
```

#### 3. Run Training

```bash
python scripts/train.py --config config/default.yaml
```

The trainer will:
1. Format each example using the Alpaca instruction template
2. Tokenize with loss masking (only response tokens contribute to loss)
3. Pad batches to the longest sequence
4. Train using HuggingFace Trainer with BF16 mixed precision
5. Save the final checkpoint to `{output_dir}/checkpoint-final/`

#### 4. Use the Fine-Tuned Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("outputs/sft-run/checkpoint-final")
tokenizer = AutoTokenizer.from_pretrained("outputs/sft-run/checkpoint-final")
```

### How Loss Masking Works

The core technique in this workflow is **selective loss masking**. For each training example:

```
[Instruction prompt tokens...] [Response tokens...] [EOS]
         ↓                              ↓
   labels = -100              labels = token_ids
   (ignored by loss)          (used for training)
```

This means the model learns to generate responses conditioned on instructions, without wasting gradient signal on predicting instruction tokens. The `IGNORE_INDEX = -100` is the standard value recognized by PyTorch's `CrossEntropyLoss`.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures.

---

## References

- [LLMBook-zh](https://github.com/LLMBook-zh/LLMBook-zh.github.io) — Source textbook and reference implementation
- [A Survey of Large Language Models](https://arxiv.org/abs/2303.18223) — Comprehensive LLM survey paper
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Trainer and model documentation
- [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) — Original Alpaca instruction format

---

## License

This project is provided for educational purposes. See the [LLMBook-zh repository](https://github.com/LLMBook-zh/LLMBook-zh.github.io) for original licensing terms.
