"""Tests for SFTDataset and DataCollatorForSupervisedDataset."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from src.data.collator import DataCollatorForSupervisedDataset, IGNORE_INDEX
from src.data.dataset import SFTDataset


def _make_args(dataset_path: str, max_length: int = 512) -> SimpleNamespace:
    return SimpleNamespace(dataset=dataset_path, model_max_length=max_length)


def _get_tokenizer() -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = 512
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _write_sample_data(path: Path) -> None:
    data = [
        {
            "instruction": "Say hello.",
            "input": "",
            "output": "Hello! How can I help you today?",
        },
        {
            "instruction": "Translate to Spanish.",
            "input": "Good morning.",
            "output": "Buenos dias.",
        },
    ]
    with open(path, "w") as f:
        json.dump(data, f)


class TestSFTDataset:
    def test_loads_examples(self, tmp_path: Path) -> None:
        data_file = tmp_path / "data.json"
        _write_sample_data(data_file)
        tokenizer = _get_tokenizer()
        args = _make_args(str(data_file))

        dataset = SFTDataset(args, tokenizer)

        assert len(dataset) == 2

    def test_returns_input_ids_and_labels(self, tmp_path: Path) -> None:
        data_file = tmp_path / "data.json"
        _write_sample_data(data_file)
        tokenizer = _get_tokenizer()
        args = _make_args(str(data_file))

        dataset = SFTDataset(args, tokenizer)
        sample = dataset[0]

        assert "input_ids" in sample
        assert "labels" in sample
        assert sample["input_ids"].dtype == torch.long
        assert sample["labels"].dtype == torch.long

    def test_prompt_tokens_are_masked(self, tmp_path: Path) -> None:
        data_file = tmp_path / "data.json"
        _write_sample_data(data_file)
        tokenizer = _get_tokenizer()
        args = _make_args(str(data_file))

        dataset = SFTDataset(args, tokenizer)
        sample = dataset[0]

        labels = sample["labels"]
        # At least some tokens should be masked (the prompt)
        assert (labels == IGNORE_INDEX).any()
        # At least some tokens should not be masked (the response)
        assert (labels != IGNORE_INDEX).any()

    def test_with_input_field(self, tmp_path: Path) -> None:
        data_file = tmp_path / "data.json"
        _write_sample_data(data_file)
        tokenizer = _get_tokenizer()
        args = _make_args(str(data_file))

        dataset = SFTDataset(args, tokenizer)
        # Second example has an input field
        sample = dataset[1]
        assert sample["input_ids"].ndim == 1


class TestDataCollator:
    def test_pads_batch(self, tmp_path: Path) -> None:
        data_file = tmp_path / "data.json"
        _write_sample_data(data_file)
        tokenizer = _get_tokenizer()
        args = _make_args(str(data_file))

        dataset = SFTDataset(args, tokenizer)
        collator = DataCollatorForSupervisedDataset(tokenizer)

        batch = collator([dataset[0], dataset[1]])

        assert batch["input_ids"].shape[0] == 2
        assert batch["labels"].shape[0] == 2
        # Both should have same sequence length after padding
        assert batch["input_ids"].shape[1] == batch["labels"].shape[1]
