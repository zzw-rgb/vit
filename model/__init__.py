"""模型工厂。

外部脚本只需要调用 create_model，不必关心具体 ViT 构造函数名字。
"""

from .vit import (
    PatchEmbed,
    VisionTransformer,
    vit_base_patch16_224,
    vit_small_patch16_224,
    vit_tiny_patch16_224,
)


MODEL_REGISTRY = {
    "tiny": vit_tiny_patch16_224,
    "vit_tiny": vit_tiny_patch16_224,
    "small": vit_small_patch16_224,
    "vit_small": vit_small_patch16_224,
    "base": vit_base_patch16_224,
    "vit_base": vit_base_patch16_224,
}


def create_model(model_name="tiny", num_classes=5, img_size=224, **kwargs):
    """按名称创建模型，并统一传入类别数和输入尺寸。"""
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        choices = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {choices}")

    return MODEL_REGISTRY[key](num_classes=num_classes, img_size=img_size, **kwargs)


__all__ = [
    "MODEL_REGISTRY",
    "PatchEmbed",
    "VisionTransformer",
    "create_model",
    "vit_base_patch16_224",
    "vit_small_patch16_224",
    "vit_tiny_patch16_224",
]
