"""Configuration: one TOML file with every hyperparameter and seed (see config.toml)."""
import tomllib
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)
