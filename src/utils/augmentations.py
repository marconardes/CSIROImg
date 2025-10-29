from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_augmentation_pipeline(config_list: Sequence[Dict[str, Any]]) -> A.Compose:
    """Build an Albumentations pipeline from the config structure."""
    transforms = []
    for item in config_list:
        name = item["name"]
        params = item.get("params", {})
        if not hasattr(A, name):
            raise ValueError(f"Albumentations transform '{name}' is not available.")
        transform_cls = getattr(A, name)
        params = params.copy()
        if name == "RandomResizedCrop" and "size" not in params:
            height = params.pop("height", None)
            width = params.pop("width", None)
            if height is not None and width is not None:
                params["size"] = (height, width)
        transforms.append(transform_cls(**params))
    transforms.append(ToTensorV2())
    return A.Compose(transforms)
