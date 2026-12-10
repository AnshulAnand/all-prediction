"""Shared task-aware operations; no CLI, file export or interactive display."""
from pathlib import Path
import json
import torch
from PIL import Image

from . import config
from .baseline import sha256
from .dataset import get_transforms
from .model import create_efficientnet_b0
from .tasks import BINARY, SUBTYPE, PREPROCESSING
from .utils import load_checkpoint


def prepare_image(image, device):
    if isinstance(image, Image.Image):
        original = image.convert("RGB").copy()
    else:
        with Image.open(image) as opened:
            original = opened.convert("RGB").copy()
    if min(original.size) < 1:
        raise ValueError("Image dimensions must be positive")
    return original, get_transforms(False)(original).unsqueeze(0).to(device)


def load_task_model(checkpoint_path, task=BINARY, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(Path(checkpoint_path), device)
    if tuple(checkpoint.get("class_names", ())) != task.class_names or checkpoint.get("image_size") != 224:
        raise ValueError("Checkpoint class order or image size does not match the requested task")
    metadata = checkpoint.get("experiment", {})
    if task == SUBTYPE:
        if metadata.get("task_id") != task.task_id or metadata.get("preprocessing") != PREPROCESSING:
            raise ValueError("Subtype task/preprocessing metadata mismatch")
        if metadata.get("split_sha256") != sha256(config.SPLIT_PATH):
            raise ValueError("Subtype checkpoint belongs to a different manifest")
    model = create_efficientnet_b0(False, num_classes=len(task.class_names))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), device


def read_selection(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    if (value.get("task_id") != SUBTYPE.task_id
            or value.get("class_names") != list(SUBTYPE.class_names)
            or value.get("split_sha256") != sha256(config.SPLIT_PATH)
            or value.get("frozen_before_test_evaluation") is not True):
        raise ValueError("Invalid subtype selection record")
    checkpoint = Path(value["selected"]["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = path.parent / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Subtype checkpoint is missing: {checkpoint}")
    if sha256(checkpoint) != value["selected"]["checkpoint_sha256"]:
        raise ValueError("Selected subtype checkpoint hash mismatch")
    value["selected"]["checkpoint"] = str(checkpoint)
    return value


def infer_preprocessed(model, tensor, original, task, gradcam=False, target_class=None):
    if target_class is not None and not gradcam:
        raise ValueError("target_class requires gradcam=True")
    target = task.target(target_class)
    model.eval()
    heatmap = overlay = explained = metadata = None
    if gradcam:
        from .gradcam import gradcam_forward, overlay_heatmap
        logits, heatmap, target, metadata = gradcam_forward(
            model, tensor, original.size, target, num_classes=len(task.class_names))
        overlay = overlay_heatmap(original, heatmap)
        explained = task.class_names[target]
    else:
        with torch.inference_mode():
            logits = model(tensor)
    if logits.shape != (1, len(task.class_names)) or not torch.isfinite(logits).all():
        description = "two-class" if task == BINARY else f"{len(task.class_names)}-class"
        raise ValueError(f"Expected finite {description} logits")
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
    label = max(range(len(probabilities)), key=probabilities.__getitem__)  # First index wins ties.
    return {"predicted_class": task.class_names[label], "predicted_label": label,
            "confidence": float(probabilities[label]), "logits": logits[0].detach().cpu().tolist(),
            "probabilities": dict(zip(task.class_names, map(float, probabilities))),
            "heatmap": heatmap, "overlay": overlay, "explained_class": explained, "gradcam": metadata}
