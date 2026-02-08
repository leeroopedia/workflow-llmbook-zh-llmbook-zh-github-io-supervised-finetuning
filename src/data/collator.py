"""Custom data collator for supervised fine-tuning.

Handles variable-length sequences by padding input_ids with the tokenizer's
pad token and labels with IGNORE_INDEX (-100) so that padding positions do
not contribute to the training loss.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import PreTrainedTokenizer

IGNORE_INDEX = -100


@dataclass
class DataCollatorForSupervisedDataset:
    """Collates variable-length SFT examples into padded batches.

    Input IDs are padded with the tokenizer's pad_token_id. Labels are padded
    with IGNORE_INDEX (-100) so padding tokens are excluded from cross-entropy
    loss computation.

    Args:
        tokenizer: HuggingFace tokenizer (used for pad_token_id).

    Example:
        >>> collator = DataCollatorForSupervisedDataset(tokenizer)
        >>> batch = collator([dataset[0], dataset[1]])
        >>> batch["input_ids"].shape
        torch.Size([2, max_seq_len])
    """

    tokenizer: PreTrainedTokenizer

    def __call__(self, instances: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        """Collate a list of instances into a padded batch.

        Args:
            instances: List of dicts with ``input_ids`` and ``labels`` keys.

        Returns:
            Dict with padded ``input_ids`` and ``labels`` tensors.
        """
        input_ids, labels = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels")
        )
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        return dict(input_ids=input_ids, labels=labels)
