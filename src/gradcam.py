"""Native PyTorch Grad-CAM; no weight updates, file I/O or interactive UI."""
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from matplotlib import colormaps

TARGET_LAYER = "features.8"


def normalize_heatmap(values: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite Grad-CAM values")
    values = values.relu()
    values = values - values.min()
    maximum = values.max()
    return values / maximum if maximum > 0 else torch.zeros_like(values)


def gradcam_forward(model, tensor: torch.Tensor, size: tuple[int, int],
                    target_class: int | None = None, *, num_classes: int = 2):
    """One forward, class-logit gradient, and a float32 HxW map in [0,1].

    Capture the final Conv2dNormActivation block output (after its SiLU),
    rather than hooking its convolution before the in-place activation.
    autograd.grad does not accumulate gradients into model parameters.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("Call Grad-CAM outside torch.inference_mode()")
    if not isinstance(num_classes,int) or isinstance(num_classes,bool) or num_classes<2:
        raise ValueError("num_classes must be an integer of at least two")
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError("Grad-CAM requires one RGB tensor [1,3,H,W]")
    if not torch.isfinite(tensor).all() or min(size) < 1:
        raise ValueError("Input must be finite and image dimensions positive")
    if target_class is not None and (not isinstance(target_class, int) or isinstance(target_class, bool)
                                     or not 0 <= target_class < num_classes):
        raise ValueError(f"Target class must be an integer in [0,{num_classes - 1}]")
    layer = model.get_submodule(TARGET_LAYER)
    captured = []
    model.eval()
    handle = layer.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.enable_grad():
            inputs = tensor.detach().clone().requires_grad_(True)
            logits = model(inputs)
            if logits.shape != (1, num_classes) or not torch.isfinite(logits).all():
                description = "two-class" if num_classes == 2 else f"{num_classes}-class"
                raise ValueError(f"Expected finite {description} logits")
            if len(captured) != 1 or captured[0].ndim != 4:
                raise ValueError("Expected one spatial activation tensor")
            activations = captured[0]
            if not torch.isfinite(activations).all():
                raise ValueError("Non-finite target activations")
            target = int(logits.detach().argmax(1).item()) if target_class is None else target_class
            gradients, = torch.autograd.grad(logits[0, target], activations)
            if not torch.isfinite(gradients).all():
                raise ValueError("Non-finite target gradients")
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            coarse = normalize_heatmap((weights * activations).sum(dim=1)[0])
            heatmap = F.interpolate(coarse[None, None], size=(size[1], size[0]),
                                    mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
            metadata = {"target_layer": TARGET_LAYER, "activation_shape": list(activations.shape),
                        "zero_heatmap": bool(coarse.max().item() == 0),
                        "heatmap_min": float(heatmap.min().item()),
                        "heatmap_max": float(heatmap.max().item())}
            return logits.detach(), heatmap.detach().cpu().numpy().astype(np.float32), target, metadata
    finally:
        handle.remove()
        captured.clear()


def color_heatmap(heatmap: np.ndarray) -> Image.Image:
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all() or heatmap.min() < 0 or heatmap.max() > 1:
        raise ValueError("Heatmap must be finite HxW values in [0,1]")
    return Image.fromarray((colormaps["inferno"](heatmap)[..., :3] * 255).round().astype(np.uint8))


def overlay_heatmap(original: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> Image.Image:
    if not 0 <= alpha <= 1 or heatmap.shape != (original.height, original.width):
        raise ValueError("Invalid overlay alpha or heatmap dimensions")
    colored = color_heatmap(heatmap)
    if not np.any(heatmap):
        return original.convert("RGB").copy()
    return Image.blend(original.convert("RGB"), colored, alpha)
