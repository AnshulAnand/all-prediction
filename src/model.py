"""EfficientNet-B0 transfer-learning model."""
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def create_efficientnet_b0(pretrained: bool = True, freeze_features: bool = True) -> nn.Module:
    """Replace the ImageNet classifier with two logits (Benign, ALL)."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = not freeze_features
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, 2)
    return model


def unfreeze_last_blocks(model: nn.Module, count: int = 2) -> None:
    """Enable optional low-rate fine-tuning of the final feature blocks."""
    for block in list(model.features.children())[-count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
