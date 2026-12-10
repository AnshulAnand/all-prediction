"""Train and select the best validation checkpoint."""
from pathlib import Path
from time import perf_counter
import random
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader

from . import config


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> dict[str, float]:
    """One pass over batches. Cross entropy accepts task-specific integer labels."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total = 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)  # Forward pass: tensor [batch, classes].
            loss = criterion(logits, labels)
            if training:
                loss.backward()  # Backpropagate gradients through trainable layers.
                optimizer.step()
        count = labels.size(0)
        total += count
        total_loss += loss.item() * count
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def fit(model: nn.Module, loaders: dict[str, DataLoader], device: torch.device,
        epochs: int = config.NUM_EPOCHS, learning_rate: float = config.LEARNING_RATE,
        checkpoint_path: Path = config.MODEL_PATH, patience: int = 4, *,
        class_names=None, checkpoint_metadata=None, resume_checkpoint=None,
        last_checkpoint_path=None, epoch_offset: int = 0,
        min_delta: float = 0.0) -> list[dict]:
    """Train classifier head, selecting lowest validation loss to avoid test peeking."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    history: list[dict] = []
    best_loss = float("inf")
    significant_loss = float("inf")
    stale_epochs = 0
    names = tuple(class_names or config.CLASS_NAMES)
    if resume_checkpoint is not None:
        saved = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        if tuple(saved["class_names"]) != names or saved["epoch"] != epoch_offset:
            raise ValueError("Resume task or epoch offset mismatch")
        if saved.get("experiment", {}).get("split_sha256") != (checkpoint_metadata or {}).get("split_sha256"):
            raise ValueError("Resume manifest mismatch")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        state = saved["training_state"]
        best_loss, significant_loss, stale_epochs = state["best_loss"], state["significant_loss"], state["stale_epochs"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epoch_offset + 1, epoch_offset + epochs + 1):
        started = perf_counter()
        train_result = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_result = run_epoch(model, loaders["val"], criterion, device)
        row = {"epoch": epoch, "train_loss": train_result["loss"],
               "train_accuracy": train_result["accuracy"], "val_loss": val_result["loss"],
               "val_accuracy": val_result["accuracy"], "seconds": perf_counter() - started}
        history.append(row)
        print(f"Epoch {epoch}/{epoch_offset + epochs} | Train Loss: {row['train_loss']:.4f} | "
              f"Train Accuracy: {row['train_accuracy']:.4f} | Val Loss: {row['val_loss']:.4f} | "
              f"Val Accuracy: {row['val_accuracy']:.4f} | {row['seconds']:.1f}s", flush=True)
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            payload = {"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                        "validation": val_result, "class_names": names,
                        "image_size": config.IMAGE_SIZE}
            if checkpoint_metadata is not None:
                payload["experiment"] = checkpoint_metadata
            torch.save(payload, checkpoint_path)
        if row["val_loss"] < significant_loss - min_delta:
            significant_loss = row["val_loss"]
            stale_epochs = 0
        else:
            stale_epochs += 1
        if last_checkpoint_path is not None:
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch, "validation": val_result, "class_names": names,
                        "image_size": config.IMAGE_SIZE, "experiment": checkpoint_metadata,
                        "training_state": {"best_loss": best_loss, "significant_loss": significant_loss,
                            "stale_epochs": stale_epochs, "python_rng": random.getstate(),
                            "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
                       last_checkpoint_path)
        if patience and stale_epochs >= patience:
            print(f"Early stopping after {epoch} epochs.", flush=True)
            break
    return history
