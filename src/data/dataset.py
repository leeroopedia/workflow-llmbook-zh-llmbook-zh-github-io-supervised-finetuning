"""SFT Dataset with instruction templates and selective loss masking.

This module implements the SFTDataset class that:
1. Loads instruction-following data from JSON files
2. Formats examples using Alpaca-style instruction templates
3. Tokenizes with loss masking so only response tokens contribute to training
"""

import json
import logging
from typing import Any

import torch
from torch import Tensor
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


class SFTDataset:
    """Dataset for supervised fine-tuning with instruction template formatting.

    Each example is formatted with an instruction template and tokenized such that
    loss is only computed on the response tokens (prompt tokens are masked with
    IGNORE_INDEX = -100).

    Args:
        args: Training arguments with ``dataset`` (path to JSON file) and
            ``model_max_length`` attributes.
        tokenizer: HuggingFace tokenizer for encoding text.

    Example:
        >>> dataset = SFTDataset(args, tokenizer)
        >>> sample = dataset[0]
        >>> sample["input_ids"].shape
        torch.Size([512])
    """

    IGNORE_INDEX = -100

    instruction_template = "\n### Instruction:\n"
    response_template = "\n### Output:\n"

    format_template = {
        "prompt_input": (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            "completes the request."
            + instruction_template
            + "{instruction}{input}"
            + response_template
        ),
        "prompt_no_input": (
            "Below is an instruction that describes a task. Write a response that "
            "appropriately completes the request."
            + instruction_template
            + "{instruction}"
            + response_template
        ),
    }

    def __init__(self, args: Any, tokenizer: PreTrainedTokenizer) -> None:
        self.args = args
        self.block_size = args.model_max_length
        self.tokenizer = tokenizer
        self.input_ids, self.labels = self._process(tokenizer)
        logger.info("Loaded %d training examples", len(self.input_ids))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])

    def encode_src_tgt(
        self, s: str, t: str, tokenizer: PreTrainedTokenizer
    ) -> tuple[Tensor, Tensor]:
        """Tokenize a prompt-response pair with loss masking on the prompt.

        The prompt portion is tokenized to determine its length. The full
        prompt+response is tokenized with an EOS token appended. Labels are
        created by cloning input IDs and setting all prompt positions to
        IGNORE_INDEX (-100).

        Args:
            s: The formatted prompt/source string.
            t: The response/target string.
            tokenizer: HuggingFace tokenizer.

        Returns:
            Tuple of (input_ids, labels) tensors where labels have prompt
            positions masked with IGNORE_INDEX.
        """
        source_id = tokenizer.encode(
            s, max_length=tokenizer.model_max_length, truncation=True
        )
        tokenizer.add_eos_token = True
        input_id = tokenizer.encode(
            s + t,
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )[0]
        tokenizer.add_eos_token = False
        label = input_id.clone()
        label[: len(source_id)] = self.IGNORE_INDEX
        return input_id, label

    def _process(
        self, tokenizer: PreTrainedTokenizer
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Load JSON data, format with templates, and tokenize all examples.

        Args:
            tokenizer: HuggingFace tokenizer.

        Returns:
            Tuple of (input_ids_list, labels_list).
        """
        input_ids: list[Tensor] = []
        labels: list[Tensor] = []

        with open(self.args.dataset, "r", encoding="utf-8") as f:
            list_data_dict = json.load(f)

        logger.info("Processing %d examples from %s", len(list_data_dict), self.args.dataset)

        for example in list_data_dict:
            example["response"] = example.pop("output")

            if "input" in example:
                s = self.format_template["prompt_input"].format_map(example)
            else:
                s = self.format_template["prompt_no_input"].format_map(example)

            t = example["response"].strip()
            input_id, label = self.encode_src_tgt(s, t, tokenizer)
            input_ids.append(input_id)
            labels.append(label)

        return input_ids, labels
