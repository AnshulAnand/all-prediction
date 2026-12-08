"""Single-image inference reusable by a future web application."""
from pathlib import Path

import torch
from PIL import Image

from . import config
from .dataset import get_transforms
from .model import create_efficientnet_b0
from .utils import get_device, load_checkpoint


def infer_image(image: Image.Image | Path | str, checkpoint_path: Path = config.MODEL_PATH,
                model: torch.nn.Module | None = None, device: torch.device | None = None,
                gradcam: bool = False, target_class: str | int | None = None) -> dict:
    """Pure in-memory inference for CLI/apps: returns scalars, PIL images and float map.

    Call with a cached model for uploads. This function performs no saving,
    subprocess execution, plotting or interactive display.
    """
    if target_class is not None and not gradcam:
        raise ValueError("target_class requires gradcam=True")
    if isinstance(target_class, str):
        names = {name.lower(): i for i, name in enumerate(config.CLASS_NAMES)}
        if target_class.lower() not in names:
            raise ValueError("Target class must be Benign or ALL")
        target_class = names[target_class.lower()]
    if target_class is not None and (not isinstance(target_class, int) or isinstance(target_class, bool)
                                     or target_class not in (0, 1)):
        raise ValueError("Target class must be Benign/0 or ALL/1")
    if isinstance(image, Image.Image):
        original = image.convert("RGB").copy()
    else:
        with Image.open(image) as opened:
            original = opened.convert("RGB").copy()
    if model is None:
        model, device = load_model(checkpoint_path, device)
    else:
        device = device or next(model.parameters()).device
    model.eval()
    tensor = get_transforms(training=False)(original).unsqueeze(0).to(device)
    heatmap = overlay = explained = metadata = None
    if gradcam:
        from .gradcam import gradcam_forward, overlay_heatmap
        logits, heatmap, target, metadata = gradcam_forward(model, tensor, original.size, target_class)
        overlay = overlay_heatmap(original, heatmap)
        explained = config.CLASS_NAMES[target]
    else:
        with torch.inference_mode():
            logits = model(tensor)
    if logits.shape != (1, 2) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite two-class logits")
    probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    label = int(probabilities[1] > probabilities[0])
    return {"predicted_class": config.CLASS_NAMES[label], "predicted_label": label,
            "confidence": float(probabilities[label]),
            "probabilities": dict(zip(config.CLASS_NAMES, map(float, probabilities))),
            "original": original, "heatmap": heatmap, "overlay": overlay,
            "explained_class": explained, "gradcam": metadata}


def load_model(checkpoint_path: Path = config.MODEL_PATH,
               device: torch.device | None = None) -> tuple[torch.nn.Module, torch.device]:
    device = device or get_device()
    checkpoint = load_checkpoint(checkpoint_path, device)
    model = create_efficientnet_b0(pretrained=False, freeze_features=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, device


def predict_image(image_path: Path, checkpoint_path: Path = config.MODEL_PATH,
                  model: torch.nn.Module | None = None,
                  device: torch.device | None = None) -> dict:
    result = infer_image(image_path, checkpoint_path, model, device)
    return {key: result[key] for key in ("predicted_class", "predicted_label", "confidence", "probabilities")}
