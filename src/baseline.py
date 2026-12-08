"""Isolated Phase 3 experiment, reusing Phase 1 data/training/evaluation."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import config
from .dataset import create_dataloaders, load_splits
from .evaluate import collect_predictions, compute_metrics, plot_confusion_matrix
from .model import CustomCNN, create_efficientnet_b0
from .train import fit
from .utils import get_device, load_checkpoint, plot_history, save_json, seed_everything
from .visualize import plot_sample_predictions


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameter_counts(model) -> dict:
    return {"total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def extra_metrics(metrics: dict) -> dict:
    """Derive Benign recall and balanced accuracy from actual confusion counts."""
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    if tn + fp == 0 or tp + fn == 0:
        raise ValueError("Both actual classes are required for balanced accuracy")
    specificity = tn / (tn + fp)
    return {**metrics, "specificity": specificity,
            "balanced_accuracy": (specificity + tp / (tp + fn)) / 2}


def checked_splits():
    frame = load_splits()
    if frame.isna().any().any() or frame.path.str.lower().duplicated().any():
        raise ValueError("Manifest contains missing values or repeated image paths")
    if not (frame.source_class.map(config.FOLDER_LABELS) == frame.label).all():
        raise ValueError("Manifest label mapping differs from project configuration")
    root = config.DATASET_ROOT.resolve()
    if not all(Path(p).resolve().is_relative_to(root) and Path(p).is_file() for p in frame.path):
        raise ValueError("Manifest images must exist under the Original dataset root")
    return frame


def new_directory(path: Path) -> None:
    """Never reuse experiment output directories or protected Phase 1 paths."""
    path = path.resolve()
    protected = [config.MODEL_PATH.parent, config.SPLIT_PATH.parent,
                 config.METRICS_PATH, config.PLOTS_PATH, config.PREDICTIONS_PATH,
                 config.PROJECT_ROOT / "notebooks", config.PROJECT_ROOT / "src"]
    if any(path == p.resolve() or path.is_relative_to(p.resolve()) for p in protected):
        raise ValueError(f"Protected project directory: {path}")
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}; choose a new directory")
    path.mkdir(parents=True, exist_ok=True)


def train_cnn(run_dir: Path, epochs: int = 3, batch_size: int = 16,
              learning_rate: float = 0.001) -> list[dict]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive")
    splits = checked_splits()
    new_directory(run_dir)
    seed_everything(config.RANDOM_SEED)
    device = get_device()
    model = CustomCNN().to(device)
    loaders = create_dataloaders(splits, batch_size=batch_size)
    metadata = {"model": "Custom CNN", "pretraining": "none; random initialization",
                "seed": config.RANDOM_SEED, "batch_size": batch_size,
                "learning_rate": learning_rate, "optimizer": "AdamW", "weight_decay": 0.01,
                "loss": "unweighted CrossEntropyLoss", "requested_epochs": epochs,
                "device": str(device), "platform": platform.platform(),
                "processor": platform.processor(), "python": platform.python_version(),
                "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                "num_workers": config.NUM_WORKERS, "image_size": config.IMAGE_SIZE,
                "split_method": "stratified_image_level", "split_sha256": sha256(config.SPLIT_PATH),
                "split_counts": {k: int(v) for k, v in splits.split.value_counts().items()},
                "started_utc": datetime.now(timezone.utc).isoformat(), **parameter_counts(model)}
    checkpoint_path = run_dir / "best_custom_cnn.pth"
    started = perf_counter()
    # Test loader is never iterated by fit; selection uses validation loss only.
    history = fit(model, loaders, device, epochs=epochs, learning_rate=learning_rate,
                  checkpoint_path=checkpoint_path)
    metadata.update({"fit_wall_seconds": perf_counter() - started,
                     "training_seconds": sum(row["seconds"] for row in history),
                     "completed_epochs": len(history)})
    checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    checkpoint["experiment"] = metadata
    torch.save(checkpoint, checkpoint_path)
    save_json({**metadata, "history": history, "checkpoint_epoch": checkpoint["epoch"]},
              run_dir / "training_history.json")
    plot_history(history, run_dir / "plots", "Custom CNN")
    print(json.dumps(metadata, indent=2), flush=True)
    return history


def evaluate_cnn(run_dir: Path, batch_size: int = 16) -> dict:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if (run_dir / "test_metrics.json").exists():
        raise FileExistsError("CNN evaluation already exists; refusing to overwrite")
    splits = checked_splits()
    device = get_device()
    path = run_dir / "best_custom_cnn.pth"
    checkpoint = load_checkpoint(path, device)
    if checkpoint["experiment"]["split_sha256"] != sha256(config.SPLIT_PATH):
        raise ValueError("Split manifest changed since CNN training")
    model = CustomCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    predictions = collect_predictions(model, create_dataloaders(splits, batch_size)["test"], device)
    metrics = extra_metrics(compute_metrics(predictions))
    metrics.update({"model": "Custom CNN", "checkpoint_epoch": checkpoint["epoch"],
                    "checkpoint_size_bytes": path.stat().st_size, "checkpoint_sha256": sha256(path),
                    "split_sha256": sha256(config.SPLIT_PATH), "device": str(device),
                    "seed": config.RANDOM_SEED, "split_method": "stratified_image_level",
                    "limitation": "Patient IDs unavailable; same-patient images may occur across splits.",
                    **parameter_counts(model)})
    save_json(metrics, run_dir / "test_metrics.json")
    pd.DataFrame(predictions).to_csv(run_dir / "test_predictions.csv", index=False)
    plot_confusion_matrix(metrics, run_dir / "plots" / "confusion_matrix.png")
    plot_sample_predictions(predictions, run_dir / "plots" / "sample_predictions.png")
    print(json.dumps(metrics, indent=2))
    return metrics


def compare_models(run_dir: Path, output_dir: Path) -> list[dict]:
    cnn = json.loads((run_dir / "test_metrics.json").read_text())
    cnn_history = json.loads((run_dir / "training_history.json").read_text())
    efficient = extra_metrics(json.loads((config.METRICS_PATH / "test_metrics.json").read_text()))
    efficient_history = json.loads((config.METRICS_PATH / "training_history.json").read_text())
    splits = checked_splits()
    if cnn["split_sha256"] != sha256(config.SPLIT_PATH):
        raise ValueError("Comparison manifest differs from evaluated CNN manifest")
    test = splits.loc[splits.split == "test"]
    for metrics in (cnn, efficient):
        if metrics["test_images"] != len(test) or list(np.asarray(metrics["confusion_matrix"]).sum(axis=1)) != [int((test.label == k).sum()) for k in (0, 1)]:
            raise ValueError("Saved test results disagree with current manifest class counts")
    efficient.update({"model": "EfficientNet-B0", "pretraining": "ImageNet IMAGENET1K_V1",
                      **parameter_counts(create_efficientnet_b0(pretrained=False)),
                      "checkpoint_size_bytes": config.MODEL_PATH.stat().st_size,
                      "checkpoint_sha256": sha256(config.MODEL_PATH),
                      "split_sha256": None, "device": "cpu (saved notebook)",
                      "hardware_details": "Historical CPU model/thread count not recorded",
                      "training_seconds": sum(r["seconds"] for r in efficient_history["history"]),
                      "completed_epochs": len(efficient_history["history"]),
                      "batch_size": efficient_history["batch_size"], "learning_rate": efficient_history["learning_rate"]})
    cnn.update({k: cnn_history[k] for k in ("pretraining", "training_seconds", "completed_epochs", "batch_size", "learning_rate")})
    rows = [efficient, cnn]
    new_directory(output_dir)
    save_json({"models": rows, "cnn_environment": {k: v for k, v in cnn_history.items() if k != "history"},
               "limitations": ["Image-level split; patient overlap cannot be ruled out.",
                   "One seed and short training budgets; no statistical superiority claim.",
                   "EfficientNet uses external pretraining and head training; CNN learns all weights from scratch.",
                   "Historical EfficientNet hardware details and manifest hash were not recorded; comparison reuses its saved results and preserved local manifest.",
                   "Training time is sum of train+validation epoch seconds; timings are from separate sessions.",
                   "Checkpoint bytes include optimizer state and metadata, not just model weights.",
                   "Frozen EfficientNet feature parameters still allowed BatchNorm running-statistic updates during training.",
                   "Academic image screening only; no clinical or patient-level validation."]}, output_dir / "model_comparison.json")
    pd.DataFrame(rows).to_csv(output_dir / "model_comparison.csv", index=False)
    plot_comparison(rows, output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for color, (name, history) in zip(("#1f77b4", "#ff7f0e"),
                                         (("EfficientNet-B0", efficient_history), ("Custom CNN", cnn_history))):
            for split, style in (("train", "--"), ("val", "-")):
                ax.plot([r["epoch"] for r in history["history"]],
                        [r[f"{split}_{metric}"] for r in history["history"]], style,
                        marker="o", color=color, label=f"{name} {split}")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"Recorded {metric}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(rows)[["model", "accuracy", "recall", "specificity", "balanced_accuracy"]].to_string(index=False))
    return rows


def plot_comparison(rows: list[dict], output_dir: Path) -> None:
    keys = ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy"]
    labels = ["Accuracy", "ALL precision", "ALL recall", "ALL F1", "Specificity", "Balanced accuracy"]
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(keys))
    for i, row in enumerate(rows):
        bars = ax.bar(x + (i - 0.5) * 0.36, [100 * row[k] for k in keys], 0.36, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set(xticks=x, xticklabels=labels, ylabel="Percent", ylim=(0, 110), title="Held-out image-level model comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "metric_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    vmax = max(max(map(max, r["confusion_matrix"])) for r in rows)
    for ax, row in zip(axes, rows):
        matrix = np.asarray(row["confusion_matrix"])
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=config.CLASS_NAMES,
               yticklabels=config.CLASS_NAMES, xlabel="Predicted", ylabel="Actual", title=row["model"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > vmax / 2 else "black")
    fig.colorbar(im, ax=axes, label="Images", shrink=0.8)
    fig.savefig(output_dir / "confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
