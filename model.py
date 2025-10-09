from typing import Tuple

import torch
import torch.nn as nn

try:
    import timm
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "timm is required. Install with: pip install timm"
    ) from e


SUPPORTED_MODELS = {
    # High-performing modern CNNs and Transformers
    "convnextv2_base": "convnextv2_base.fcmae_ft_in22k",
    "convnextv2_large": "convnextv2_large.fcmae_ft_in22k",
    "efficientnetv2_m": "efficientnetv2_m",
    "efficientnetv2_l": "efficientnetv2_l",
    "swin_base": "swin_base_patch4_window7_224",
    "vit_base": "vit_base_patch16_224",
}


def create_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.2,
) -> nn.Module:
    """Create a timm model with the specified head for classification."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_name '{model_name}'. Supported: {list(SUPPORTED_MODELS.keys())}")

    timm_name = SUPPORTED_MODELS[model_name]
    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )
    return model


def move_to_device(model: nn.Module) -> Tuple[nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    # Optional: channels-last memory format often speeds up CNNs on Ampere
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:
        pass
    return model, device
