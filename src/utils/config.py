"""Configuration loading utilities.

Converts YAML config files into command-line argument lists compatible
with HfArgumentParser.
"""

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration key-value pairs.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config or {}


def config_to_args(config: dict[str, Any]) -> list[str]:
    """Convert a config dictionary to a list of CLI-style arguments.

    Args:
        config: Dictionary of config key-value pairs.

    Returns:
        List of strings like ``["--key", "value", ...]``.

    Example:
        >>> config_to_args({"learning_rate": 2e-5, "bf16": True})
        ['--learning_rate', '2e-05', '--bf16', 'True']
    """
    args = []
    for key, value in config.items():
        args.append(f"--{key}")
        args.append(str(value))
    return args
