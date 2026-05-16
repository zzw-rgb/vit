"""计算 ImageFolder 数据集的 RGB 均值和标准差。

如果换了新数据集，可以先运行：
    python utils/mean_std.py --data-dir dataset/train

然后把输出的 mean/std 写入 utils/common.py。
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

try:
    from utils.common import ConvertToRGB
except ModuleNotFoundError:
    from common import ConvertToRGB


def parse_args(argv=None):
    """解析统计参数。"""
    parser = argparse.ArgumentParser(description="Compute dataset RGB mean and std.")
    parser.add_argument("--data-dir", default="dataset/train", help="ImageFolder root directory.")
    parser.add_argument("--img-size", type=int, default=224, help="Resize size before statistics.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    """遍历数据集，按像素累计每个通道的一阶和二阶矩。"""
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    transform = transforms.Compose(
        [
            ConvertToRGB(),
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
        ]
    )
    dataset = ImageFolder(data_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # 分批累加，避免一次性把所有图片加载进内存。
    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)
    pixel_count = 0

    for images, _ in loader:
        pixels = images.size(0) * images.size(2) * images.size(3)
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_sq_sum += (images**2).sum(dim=(0, 2, 3))
        pixel_count += pixels

    mean = channel_sum / pixel_count
    std = (channel_sq_sum / pixel_count - mean**2).sqrt()

    print("mean =", [round(x, 10) for x in mean.tolist()])
    print("std  =", [round(x, 10) for x in std.tolist()])


if __name__ == "__main__":
    main()
