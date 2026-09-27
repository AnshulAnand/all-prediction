"""Single-image inference reusable by a future web application."""
from pathlib import Path

import torch
from PIL import Image

from . import config
from .dataset import get_transforms
from .model import create_efficientnet_b0
from .utils import get_device, load_checkpoint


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
    if model is None:
        model, device = load_model(checkpoint_path, device)
    else:
        device = device or next(model.parameters()).device
    with Image.open(image_path) as image:
        tensor = get_transforms(training=False)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    label = int(probabilities[1] > probabilities[0])
    return {"predicted_class": config.CLASS_NAMES[label], "predicted_label": label,
            "confidence": float(probabilities[label]),
            "probabilities": dict(zip(config.CLASS_NAMES, map(float, probabilities)))}
