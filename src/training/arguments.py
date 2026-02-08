"""Training argument definitions for supervised fine-tuning.

Extends HuggingFace TrainingArguments with SFT-specific fields for
model path, dataset path, and context window size.
"""

from dataclasses import dataclass

from transformers import TrainingArguments
from transformers.hf_argparser import HfArg


@dataclass
class SFTArguments(TrainingArguments):
    """Arguments for supervised fine-tuning.

    Extends ``TrainingArguments`` with fields for model selection,
    dataset path, and sequence length configuration.

    Attributes:
        model_name_or_path: HuggingFace model ID or local path
            (e.g., ``meta-llama/Llama-2-7b-hf``).
        dataset: Path to a JSON file containing instruction-following data
            with ``instruction``, optional ``input``, and ``output`` fields.
        model_max_length: Maximum sequence length for tokenization and training.
        save_only_model: If True, only save model weights (not optimizer state).
        bf16: Enable BF16 mixed-precision training.
    """

    model_name_or_path: str = HfArg(
        default=None,
        help="The model name or path, e.g., `meta-llama/Llama-2-7b-hf`",
    )
    dataset: str = HfArg(
        default="",
        help="Path to JSON dataset file with instruction/input/output fields.",
    )
    model_max_length: int = HfArg(
        default=2048,
        help="The maximum sequence length.",
    )
    save_only_model: bool = HfArg(
        default=True,
        help="When checkpointing, whether to only save the model.",
    )
    bf16: bool = HfArg(
        default=True,
        help="Whether to use bf16 (mixed) precision instead of 32-bit.",
    )
