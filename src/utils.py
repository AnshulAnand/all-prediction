"""Small reusable experiment helpers."""
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib.pyplot as plt


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def plot_history(history: list[dict], output_dir: Path, model_name: str = "EfficientNet-B0") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row[f"train_{metric}"] for row in history], marker="o", label="Train")
        ax.plot(epochs, [row[f"val_{metric}"] for row in history], marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"{model_name} {metric}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"training_{metric}.png", dpi=160)
        plt.close(fig)
