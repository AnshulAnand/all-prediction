"""Train and select the best validation checkpoint."""
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from . import config


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> dict[str, float]:
    """One pass over batches. Loss compares two model logits with integer labels."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total = 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)  # Forward pass: tensor [batch, 2].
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
        checkpoint_path: Path = config.MODEL_PATH, patience: int = 4) -> list[dict]:
    """Train classifier head, selecting lowest validation loss to avoid test peeking."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    history: list[dict] = []
    best_loss = float("inf")
    stale_epochs = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        train_result = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_result = run_epoch(model, loaders["val"], criterion, device)
        row = {"epoch": epoch, "train_loss": train_result["loss"],
               "train_accuracy": train_result["accuracy"], "val_loss": val_result["loss"],
               "val_accuracy": val_result["accuracy"], "seconds": perf_counter() - started}
        history.append(row)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {row['train_loss']:.4f} | "
              f"Train Accuracy: {row['train_accuracy']:.4f} | Val Loss: {row['val_loss']:.4f} | "
              f"Val Accuracy: {row['val_accuracy']:.4f} | {row['seconds']:.1f}s", flush=True)
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            stale_epochs = 0
            torch.save({"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                        "validation": val_result, "class_names": config.CLASS_NAMES,
                        "image_size": config.IMAGE_SIZE}, checkpoint_path)
        else:
            stale_epochs += 1
            if patience and stale_epochs >= patience:
                print(f"Early stopping after {epoch} epochs.", flush=True)
                break
    return history
