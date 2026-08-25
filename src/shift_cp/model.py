"""Model factory; imports torchvision only when a model is actually requested."""

from .runtime import require_torch


def build_resnet18(num_classes=10, pretrained=False, freeze_backbone=False):
    torch = require_torch()
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError(
            "torchvision is required for the ResNet-18 baseline."
        ) from exc

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model
