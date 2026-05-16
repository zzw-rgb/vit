"""训练、测试、预测共用的小工具。"""

import json
import random
from pathlib import Path

import torch
from PIL import ImageFile
from torchvision import transforms

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


DEFAULT_MEAN = [0.4986666738986969, 0.4915890693664551, 0.39318886399269104]
DEFAULT_STD = [0.25994840264320374, 0.25293537974357605, 0.2746676504611969]

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ConvertToRGB:
    """把灰度图、RGBA 图等统一转成 3 通道 RGB。"""

    def __call__(self, image):
        return image.convert("RGB")


def ensure_dir(path):
    """确保目录存在，并返回 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed):
    """固定随机种子，减少每次运行之间的随机波动。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if np is not None:
        np.random.seed(seed)


def get_device(device="auto"):
    """根据参数选择运行设备；auto 会优先使用 CUDA。"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def save_json(data, path):
    """保存 JSON 配置或指标。"""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def torch_load(path, map_location=None):
    """兼容新版 PyTorch 的 weights_only 参数。"""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def get_transforms(img_size=224, train=False, mean=None, std=None):
    """返回图像预处理流程。

    训练时使用轻量数据增强；验证、测试和预测时使用确定性预处理，
    保证同一张图片每次推理结果稳定。
    """
    mean = mean or DEFAULT_MEAN
    std = std or DEFAULT_STD

    if train:
        return transforms.Compose(
            [
                ConvertToRGB(),
                transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    resize_size = int(img_size * 1.14)
    return transforms.Compose(
        [
            ConvertToRGB(),
            transforms.Resize(resize_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def stratified_split_indices(targets, val_split=0.2, seed=42):
    """按类别分层切分索引，避免小数据集验证集类别缺失。"""
    targets_by_class = {}
    for index, target in enumerate(targets):
        targets_by_class.setdefault(target, []).append(index)

    rng = random.Random(seed)
    train_indices = []
    val_indices = []

    for indices in targets_by_class.values():
        indices = list(indices)
        rng.shuffle(indices)

        if val_split <= 0 or len(indices) <= 1:
            train_indices.extend(indices)
            continue

        val_count = int(round(len(indices) * val_split))
        val_count = max(1, min(val_count, len(indices) - 1))
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def limit_indices(indices, max_samples=0, seed=42):
    """限制样本数量，主要用于快速 smoke test。"""
    indices = list(indices)
    if not max_samples or max_samples <= 0 or max_samples >= len(indices):
        return indices

    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices[:max_samples]


def count_parameters(model):
    """统计可训练参数量。"""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
