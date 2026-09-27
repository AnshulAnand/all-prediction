"""Dataset and prediction figures for the report and notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from . import config


def plot_class_distribution(frame: pd.DataFrame,
                            path: Path = config.PLOTS_PATH / "class_distribution.png") -> None:
    counts = frame["source_class"].value_counts().reindex(config.FOLDER_LABELS).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values, color=["#4e79a7", "#e15759", "#f28e2b", "#b07aa1"])
    ax.bar_label(bars)
    ax.set(title="Original image distribution", xlabel="Source folder", ylabel="Images")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sample_images(frame: pd.DataFrame,
                       path: Path = config.PLOTS_PATH / "sample_images.png") -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
    for ax, folder in zip(axes, config.FOLDER_LABELS):
        image_path = Path(frame.loc[frame["source_class"] == folder, "path"].iloc[0])
        with Image.open(image_path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{folder} → {config.CLASS_NAMES[config.FOLDER_LABELS[folder]]}")
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sample_predictions(predictions: list[dict],
                            path: Path = config.PREDICTIONS_PATH / "sample_predictions.png") -> None:
    correct = [p for p in predictions if p["actual_label"] == p["predicted_label"]]
    incorrect = [p for p in predictions if p["actual_label"] != p["predicted_label"]]
    # Show the clinically important false-negative error first, if one exists.
    incorrect.sort(key=lambda p: p["actual_label"] != 1)
    selected = incorrect[:4]
    for label in (0, 1):
        selected.extend([p for p in correct if p["actual_label"] == label][:2])
    fig, axes = plt.subplots(2, 4, figsize=(13, 9))
    for ax, item in zip(axes.flat, selected):
        with Image.open(item["path"]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"Actual: {config.CLASS_NAMES[item['actual_label']]}\n"
                     f"Pred: {config.CLASS_NAMES[item['predicted_label']]} "
                     f"({item['confidence']:.1%})", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[len(selected):]:
        ax.axis("off")
    fig.suptitle("Held-out test predictions (errors shown first)")
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
