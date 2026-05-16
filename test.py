"""ViT 测试入口。

读取训练得到的 checkpoint，在 dataset/test 上评估分类效果，并把指标、
逐图预测结果和混淆矩阵输出到 runs/test_* 目录。
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from config import DATA_CONFIG, MODEL_CONFIG, TEST_CONFIG
from model import create_model
from utils.common import ensure_dir, get_device, get_transforms, limit_indices, save_json, set_seed, torch_load
from utils.metrics import (
    AverageMeter,
    plot_confusion_matrix,
    reduce_logits,
    update_confusion_matrix,
    write_predictions_csv,
)


class IndexedImageFolder(ImageFolder):
    """在 ImageFolder 返回值里额外带上图片路径，便于写 predictions.csv。"""

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        path = self.samples[index][0]
        return image, target, path


def parse_args(argv=None):
    """解析测试参数。"""
    parser = argparse.ArgumentParser(description="Evaluate a trained Vision Transformer checkpoint.")
    parser.add_argument("--data-dir", default=DATA_CONFIG["test_dir"], help="ImageFolder test directory.")
    parser.add_argument("--checkpoint", default=TEST_CONFIG["checkpoint"])
    parser.add_argument("--model", default="", help=f"Override checkpoint model name. Config default: {MODEL_CONFIG['name']}.")
    parser.add_argument("--img-size", type=int, default=0, help="Override checkpoint image size.")
    parser.add_argument("--batch-size", type=int, default=TEST_CONFIG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=DATA_CONFIG["num_workers"])
    parser.add_argument("--device", default=TEST_CONFIG["device"])
    parser.add_argument("--runs-dir", default=TEST_CONFIG["runs_dir"])
    parser.add_argument("--seed", type=int, default=TEST_CONFIG["seed"])
    parser.add_argument("--max-samples", type=int, default=TEST_CONFIG["max_samples"], help="Debug limit; 0 means full test set.")
    return parser.parse_args(argv)


def build_loader(args, img_size):
    """构建测试 DataLoader；预处理尺寸优先使用 checkpoint 中记录的 img_size。"""
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {data_dir}")

    dataset = IndexedImageFolder(data_dir, transform=get_transforms(img_size, train=False))
    if len(dataset) == 0:
        raise RuntimeError(f"No images found under {data_dir}")

    # max_samples 用于快速检查流程，正式测试保持 0。
    indices = limit_indices(range(len(dataset)), args.max_samples, args.seed)
    data = Subset(dataset, indices) if len(indices) != len(dataset) else dataset
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset.classes, len(data)


def load_model(args, device):
    """从 checkpoint 还原模型结构、类别数、输入尺寸和权重。"""
    checkpoint = torch_load(args.checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model_name = args.model or checkpoint.get("model", "tiny")
        img_size = args.img_size or int(checkpoint.get("img_size", 224))
        class_names = checkpoint.get("class_names")
        num_classes = int(checkpoint.get("num_classes", len(class_names) if class_names else 5))
        state_dict = checkpoint["model_state"]
    else:
        model_name = args.model or "tiny"
        img_size = args.img_size or 224
        class_names = None
        num_classes = 5
        state_dict = checkpoint

    model = create_model(model_name, num_classes=num_classes, img_size=img_size).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, model_name, img_size, class_names


def class_remap(dataset_classes, checkpoint_classes):
    """对齐测试集类别顺序和 checkpoint 类别顺序。

    ImageFolder 会按文件夹名字排序类别。只要类别名字相同，即使顺序变化，
    也可以通过这个映射把 label 转回训练时的类别索引。
    """
    if checkpoint_classes is None:
        return list(range(len(dataset_classes))), dataset_classes

    missing = [name for name in dataset_classes if name not in checkpoint_classes]
    if missing:
        raise ValueError(f"Test classes not found in checkpoint classes: {missing}")

    return [checkpoint_classes.index(name) for name in dataset_classes], checkpoint_classes


@torch.no_grad()
def evaluate(model, loader, device, class_names, dataset_classes, target_map):
    """执行测试，返回总体指标、混淆矩阵和逐图预测记录。"""
    criterion = nn.CrossEntropyLoss()
    loss_meter = AverageMeter()
    matrix = torch.zeros(len(class_names), len(class_names), dtype=torch.long)
    correct = 0
    total = 0
    rows = []

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        # labels 是测试集自己的类别索引，需要映射到 checkpoint 的类别索引。
        mapped_labels = torch.tensor([target_map[int(x)] for x in labels], device=device)

        outputs = reduce_logits(model(images))
        loss = criterion(outputs, mapped_labels)
        probs = outputs.softmax(dim=1)
        confidence, preds = probs.max(dim=1)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        correct += (preds == mapped_labels).sum().item()
        total += batch_size
        update_confusion_matrix(matrix, preds.cpu(), mapped_labels.cpu())

        # 保存逐图结果，后面可以直接打开 CSV 排查错分样本。
        for path, raw_target, pred, conf in zip(paths, labels, preds.cpu(), confidence.cpu()):
            true_name = dataset_classes[int(raw_target)]
            pred_name = class_names[int(pred)]
            rows.append(
                {
                    "path": path,
                    "true_label": true_name,
                    "pred_label": pred_name,
                    "confidence": f"{float(conf):.6f}",
                    "correct": str(true_name == pred_name),
                }
            )

    return {
        "loss": loss_meter.avg,
        "acc": correct / total if total else 0.0,
        "count": total,
        "confusion_matrix": matrix,
        "predictions": rows,
    }


def main(argv=None):
    """测试主流程。"""
    args = parse_args(argv)
    set_seed(args.seed)

    device = get_device(args.device)
    model, model_name, img_size, checkpoint_classes = load_model(args, device)
    loader, dataset_classes, sample_count = build_loader(args, img_size)
    target_map, class_names = class_remap(dataset_classes, checkpoint_classes)

    run_name = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{model_name}"
    run_dir = ensure_dir(Path(args.runs_dir) / run_name)

    result = evaluate(model, loader, device, class_names, dataset_classes, target_map)
    matrix = result.pop("confusion_matrix")
    predictions = result.pop("predictions")

    save_json(
        {
            "checkpoint": str(args.checkpoint),
            "data_dir": str(args.data_dir),
            "model": model_name,
            "img_size": img_size,
            "classes": class_names,
            "dataset_classes": dataset_classes,
            "sample_count": sample_count,
            **result,
        },
        run_dir / "test_metrics.json",
    )
    write_predictions_csv(predictions, run_dir / "predictions.csv")
    plot_confusion_matrix(matrix, class_names, run_dir / "test_confusion_matrix.png", "Test Confusion Matrix")

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test samples: {result['count']}")
    print(f"Test loss: {result['loss']:.4f}")
    print(f"Test acc: {result['acc']:.4f}")
    print(f"Run outputs: {run_dir}")


if __name__ == "__main__":
    main()
