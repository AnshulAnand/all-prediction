"""Held-out classification metrics and confusion matrix."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from . import config


def collect_predictions(model: torch.nn.Module, loader: DataLoader,
                        device: torch.device) -> list[dict]:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images, labels, paths in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            for label, path, probs in zip(labels.tolist(), paths, probabilities):
                predictions.append({"path": path, "actual_label": label,
                                    "predicted_label": int(np.argmax(probs)),
                                    "confidence": float(np.max(probs)),
                                    "benign_probability": float(probs[0]),
                                    "all_probability": float(probs[1])})
    return predictions


def compute_metrics(predictions: list[dict]) -> dict:
    actual = [item["actual_label"] for item in predictions]
    predicted = [item["predicted_label"] for item in predictions]
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=[1], zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {"accuracy": float(accuracy_score(actual, predicted)),
            "precision": float(precision[0]), "recall": float(recall[0]),
            "f1": float(f1[0]), "true_negative": int(tn),
            "false_positive": int(fp), "false_negative": int(fn),
            "true_positive": int(tp), "confusion_matrix": matrix.tolist(),
            "positive_class": "ALL", "test_images": len(actual)}


def plot_confusion_matrix(metrics: dict, path: Path = config.PLOTS_PATH / "confusion_matrix.png") -> None:
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, label="Image count")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=config.CLASS_NAMES,
           yticklabels=config.CLASS_NAMES, xlabel="Predicted", ylabel="Actual",
           title="Held-out test confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
