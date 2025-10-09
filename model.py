from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn

# We use timm for SOTA backbones
try:
    import timm
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "timm is required. Install with: pip install timm"
    ) from exc


BackboneName = Literal[
    "efficientnetv2_s",  # good accuracy-speed tradeoff
    "convnext_tiny",
    "swin_tiny_patch4_window7_224",
    "vit_base_patch16_224",
]


@dataclass
class ModelConfig:
    backbone: BackboneName = "convnext_tiny"
    num_classes: int = 10
    pretrained: bool = True
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    freeze_backbone_until: Optional[str] = None  # e.g., "stages.2" for convnext, or None


def _replace_classifier(model: nn.Module, num_classes: int) -> nn.Module:
    """Replace the classifier head in a timm model with correct num_classes."""
    if hasattr(model, "get_classifier") and hasattr(model, "reset_classifier"):
        in_features = model.get_classifier()
        # timm's get_classifier returns layer or name depending on model; safer to query feature dim via default
        if isinstance(in_features, nn.Module):
            # some models return the head module; fetch its in_features
            if hasattr(in_features, "in_features"):
                model.reset_classifier(num_classes=num_classes)
                return model
        # generic reset
        model.reset_classifier(num_classes=num_classes)
        return model

    # Fallback common patterns
    for attr in ["classifier", "fc", "head", "head.fc"]:
        obj = model
        try:
            for part in attr.split('.'):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.Linear):
            in_dim = obj.in_features
            new_fc = nn.Linear(in_dim, num_classes)
            parent = model
            parts = attr.split('.')
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_fc)
            return model

    raise RuntimeError("Unsupported model head structure for classifier replacement")


def _freeze_until(model: nn.Module, until: Optional[str]) -> None:
    """Optionally freeze parameters until a given module path prefix."""
    if not until:
        return
    freeze = True
    for name, param in model.named_parameters():
        if name.startswith(until):
            freeze = False
        param.requires_grad = not freeze


def create_model(cfg: ModelConfig) -> nn.Module:
    model = timm.create_model(
        cfg.backbone,
        pretrained=cfg.pretrained,
        num_classes=0,  # create without classifier; we'll set our own
        drop_rate=cfg.drop_rate,
        drop_path_rate=cfg.drop_path_rate,
    )
    model = _replace_classifier(model, cfg.num_classes)
    _freeze_until(model, cfg.freeze_backbone_until)
    return model


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
