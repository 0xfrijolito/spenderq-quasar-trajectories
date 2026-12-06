"""Central configuration, reproducibility seed, and hardware utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root containing config.yaml."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "config.yaml").is_file():
            return candidate
    raise FileNotFoundError("Could not find config.yaml in current or parent directories.")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml and environment variables from .env."""
    root = find_project_root()
    load_dotenv(root / ".env")
    cfg_file = Path(config_path) if config_path else (root / "config.yaml")
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(root)
    return cfg


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and (if installed) PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_torch_device(cfg: dict[str, Any]) -> str:
    """Return configured CUDA device if available, else automatic CPU fallback."""
    hw = cfg.get("hardware", {})
    if not hw.get("use_gpu", False):
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return hw.get("gpu_device", "cuda:0")
    except ImportError:
        pass
    return "cpu"
