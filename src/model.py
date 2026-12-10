"""EfficientNet-B0 transfer-learning model."""
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def create_efficientnet_b0(pretrained: bool = True, freeze_features: bool = True,
                          *, num_classes: int = 2) -> nn.Module:
    """Replace the classifier; the historical binary contract is the default."""
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least two")
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = not freeze_features
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, num_classes)
    return model


def unfreeze_last_blocks(model: nn.Module, count: int = 2) -> None:
    """Enable optional low-rate fine-tuning of the final feature blocks."""
    for block in list(model.features.children())[-count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True


class CustomCNN(nn.Module):
    """Small randomly initialized baseline; no pretrained weights or BatchNorm."""

    def __init__(self) -> None:
        super().__init__()
        blocks = []
        channels = 3
        for output_channels in (16, 32, 64):
            blocks.extend([nn.Conv2d(channels, output_channels, 3, padding=1),
                           nn.ReLU(), nn.MaxPool2d(2)])
            channels = output_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 2)

    def forward(self, images):
        return self.classifier(self.pool(self.features(images)).flatten(1))
