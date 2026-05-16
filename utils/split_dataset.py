"""把原始类别文件夹数据集划分成 dataset/train 和 dataset/test。

原始结构示例：
    animals/
        butterfly/*.jpg
        cow/*.jpg

输出结构：
    dataset/
        train/butterfly/*.jpg
        test/butterfly/*.jpg
"""

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv=None):
    """解析数据集划分参数。"""
    parser = argparse.ArgumentParser(description="Split a class-folder image dataset.")
    parser.add_argument("--source-dir", default="animals", help="Raw dataset root with class subfolders.")
    parser.add_argument("--target-dir", default="dataset", help="Output root for train/test folders.")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them.")
    return parser.parse_args(argv)


def split_dataset(source_dir, target_dir, train_ratio=0.9, seed=42, copy=True):
    """按类别分别随机划分，避免某个类别只出现在 train 或 test。"""
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in (0, 1).")

    rng = random.Random(seed)
    # 默认复制文件，避免误删原始数据；需要移动时显式加 --move。
    transfer = shutil.copy2 if copy else shutil.move

    train_dir = target_dir / "train"
    test_dir = target_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for class_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        images = [path for path in class_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
        rng.shuffle(images)
        split_at = int(len(images) * train_ratio)

        for phase, phase_images in (("train", images[:split_at]), ("test", images[split_at:])):
            output_dir = target_dir / phase / class_dir.name
            output_dir.mkdir(parents=True, exist_ok=True)
            for image_path in phase_images:
                transfer(str(image_path), str(output_dir / image_path.name))

        print(f"{class_dir.name}: train={split_at}, test={len(images) - split_at}")

    print(f"Dataset written to: {target_dir}")


def main(argv=None):
    args = parse_args(argv)
    split_dataset(
        source_dir=args.source_dir,
        target_dir=args.target_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy=not args.move,
    )


if __name__ == "__main__":
    main()
