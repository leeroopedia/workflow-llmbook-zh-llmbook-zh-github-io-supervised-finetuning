#!/usr/bin/env python3
"""Prepare and validate instruction-following data for SFT.

Reads a JSON dataset, validates the required fields, and prints statistics.
Optionally creates a small sample for testing.

Usage:
    python scripts/prepare_data.py --input data/alpaca_data.json
    python scripts/prepare_data.py --input data/alpaca_data.json --sample 100 --output data/sample.json
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def validate_example(example: dict, idx: int) -> list[str]:
    """Validate a single example and return a list of issues."""
    issues = []
    if "instruction" not in example:
        issues.append(f"Example {idx}: missing 'instruction' field")
    if "output" not in example:
        issues.append(f"Example {idx}: missing 'output' field")
    if "instruction" in example and not example["instruction"].strip():
        issues.append(f"Example {idx}: empty 'instruction' field")
    if "output" in example and not example["output"].strip():
        issues.append(f"Example {idx}: empty 'output' field")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to input JSON file"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Path to write sampled output"
    )
    parser.add_argument(
        "--sample", type=int, default=None, help="Number of examples to sample"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    logger.info("Loaded %d examples from %s", len(data), input_path)

    # Validate
    all_issues: list[str] = []
    has_input_count = 0
    for idx, example in enumerate(data):
        all_issues.extend(validate_example(example, idx))
        if "input" in example and example["input"].strip():
            has_input_count += 1

    if all_issues:
        logger.warning("Found %d issues:", len(all_issues))
        for issue in all_issues[:20]:
            logger.warning("  %s", issue)
        if len(all_issues) > 20:
            logger.warning("  ... and %d more", len(all_issues) - 20)
    else:
        logger.info("All examples passed validation")

    logger.info("Statistics:")
    logger.info("  Total examples: %d", len(data))
    logger.info("  With input field: %d (%.1f%%)", has_input_count, 100 * has_input_count / len(data) if data else 0)
    logger.info("  Without input field: %d", len(data) - has_input_count)

    # Sample
    if args.sample and args.output:
        random.seed(args.seed)
        sampled = random.sample(data, min(args.sample, len(data)))
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(sampled, f, indent=2, ensure_ascii=False)
        logger.info("Wrote %d sampled examples to %s", len(sampled), output_path)


if __name__ == "__main__":
    main()
