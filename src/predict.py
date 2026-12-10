"""Single-image inference reusable by a future web application."""
from pathlib import Path

import torch
from PIL import Image

from . import config
from .dataset import get_transforms
from .model import create_efficientnet_b0
from .utils import get_device, load_checkpoint
from .inference_core import prepare_image, infer_preprocessed
from .tasks import BINARY


def infer_image(image: Image.Image | Path | str, checkpoint_path: Path = config.MODEL_PATH,
                model: torch.nn.Module | None = None, device: torch.device | None = None,
                gradcam: bool = False, target_class: str | int | None = None) -> dict:
    """Pure in-memory inference for CLI/apps: returns scalars, PIL images and float map.

    Call with a cached model for uploads. This function performs no saving,
    subprocess execution, plotting or interactive display.
    """
    # Keep target validation ahead of model loading, as in the binary API.
    if target_class is not None and not gradcam:
        raise ValueError("target_class requires gradcam=True")
    BINARY.target(target_class)
    if model is None:
        model, device = load_model(checkpoint_path, device)
    else:
        device = device or next(model.parameters()).device
    original, tensor = prepare_image(image, device)
    result = infer_preprocessed(model, tensor, original, BINARY, gradcam, target_class)
    result.pop("logits")  # The existing public result fields remain unchanged.
    return {**result, "original": original}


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
