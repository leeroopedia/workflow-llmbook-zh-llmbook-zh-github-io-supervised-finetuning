"""SFT training loop using HuggingFace Trainer.

Orchestrates model loading, dataset preparation, and the training loop.
"""

import logging

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

from src.data.collator import DataCollatorForSupervisedDataset
from src.data.dataset import SFTDataset
from src.training.arguments import SFTArguments

logger = logging.getLogger(__name__)


def run_training(args: SFTArguments) -> None:
    """Execute the full SFT training pipeline.

    Steps:
        1. Load tokenizer with right-padding and no automatic EOS.
        2. Load pre-trained causal LM (with FlashAttention-2 if available).
        3. Build the SFT dataset from the instruction-following JSON file.
        4. Run training via HuggingFace Trainer.
        5. Save the final model checkpoint and trainer state.

    Args:
        args: Parsed SFT training arguments.
    """
    logger.info("Loading tokenizer from %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        add_eos_token=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token (%s)", tokenizer.eos_token)

    logger.info("Loading model from %s", args.model_name_or_path)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            attn_implementation="flash_attention_2",
        )
        logger.info("Model loaded with FlashAttention-2")
    except (ImportError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
        logger.info("Model loaded with default attention (FlashAttention-2 not available)")

    logger.info("Building SFT dataset from %s", args.dataset)
    train_dataset = SFTDataset(args, tokenizer)
    data_collator = DataCollatorForSupervisedDataset(tokenizer)

    logger.info("Starting training")
    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    trainer.train()

    save_path = args.output_dir + "/checkpoint-final"
    logger.info("Saving final model to %s", save_path)
    trainer.save_model(save_path)
    trainer.save_state()
    logger.info("Training complete")
