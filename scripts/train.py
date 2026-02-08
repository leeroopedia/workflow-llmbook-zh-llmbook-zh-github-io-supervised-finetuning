#!/usr/bin/env python3
"""Train a language model with supervised fine-tuning (SFT).

Supports two modes:
  1. YAML config file: python scripts/train.py --config config/default.yaml
  2. CLI arguments:    python scripts/train.py --model_name_or_path meta-llama/Llama-2-7b-hf ...

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import HfArgumentParser

from src.training.arguments import SFTArguments
from src.training.trainer import run_training
from src.utils.config import config_to_args, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    # Check if --config is specified (peek at args before HfArgumentParser)
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, remaining = pre_parser.parse_known_args()

    if pre_args.config:
        logger.info("Loading configuration from %s", pre_args.config)
        config = load_config(pre_args.config)
        cli_args = config_to_args(config) + remaining
        parser = HfArgumentParser(SFTArguments)
        (args,) = parser.parse_args_into_dataclasses(args=cli_args)
    else:
        parser = HfArgumentParser(SFTArguments)
        (args,) = parser.parse_args_into_dataclasses()

    if not args.model_name_or_path:
        logger.error("--model_name_or_path is required")
        sys.exit(1)

    if not args.dataset:
        logger.error("--dataset is required")
        sys.exit(1)

    logger.info("Starting supervised fine-tuning")
    logger.info("  Model: %s", args.model_name_or_path)
    logger.info("  Dataset: %s", args.dataset)
    logger.info("  Max length: %d", args.model_max_length)
    logger.info("  Output: %s", args.output_dir)

    run_training(args)

    logger.info("Done!")


if __name__ == "__main__":
    main()
