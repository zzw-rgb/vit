"""ViT 训练入口。

主要流程：
1. 从 ImageFolder 格式的数据集中按类别分层切分训练集/验证集。
2. 创建 ViT 模型、优化器和学习率调度器。
3. 每轮训练后保存 last 权重；验证指标刷新时保存 best 权重。
4. 将 loss/accuracy 曲线、CSV 日志、混淆矩阵等输出到 runs。
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG
from model import create_model
from utils.common import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    count_parameters,
    ensure_dir,
    get_device,
    get_transforms,
    limit_indices,
    save_json,
    set_seed,
    stratified_split_indices,
    torch_load,
)
from utils.metrics import (
    AverageMeter,
    accuracy,
    plot_confusion_matrix,
    plot_history,
    reduce_logits,
    update_confusion_matrix,
    write_history_csv,
)


def parse_args(argv=None):
    """解析训练参数；默认值尽量保持小项目开箱即用。"""
    parser = argparse.ArgumentParser(description="Train a Vision Transformer classifier.")
    parser.add_argument("--train-dir", default=DATA_CONFIG["train_dir"], help="ImageFolder training directory.")
    parser.add_argument(
        "--model",
        default=MODEL_CONFIG["name"],
        choices=["tiny", "small", "base", "vit_tiny", "vit_small", "vit_base"],
    )
    parser.add_argument("--img-size", type=int, default=DATA_CONFIG["img_size"])
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAIN_CONFIG["lr"])
    parser.add_argument("--weight-decay", type=float, default=TRAIN_CONFIG["weight_decay"])
    parser.add_argument("--val-split", type=float, default=TRAIN_CONFIG["val_split"])
    parser.add_argument("--num-workers", type=int, default=DATA_CONFIG["num_workers"])
    parser.add_argument("--seed", type=int, default=TRAIN_CONFIG["seed"])
    parser.add_argument("--device", default=TRAIN_CONFIG["device"])
    parser.add_argument("--weights-dir", default=TRAIN_CONFIG["weights_dir"])
    parser.add_argument("--runs-dir", default=TRAIN_CONFIG["runs_dir"])
    parser.add_argument("--resume", default=TRAIN_CONFIG["resume"], help="Optional checkpoint path to resume from.")
    parser.add_argument("--drop-rate", type=float, default=MODEL_CONFIG["drop_rate"])
    parser.add_argument("--attn-drop-rate", type=float, default=MODEL_CONFIG["attn_drop_rate"])
    parser.add_argument("--drop-path-rate", type=float, default=MODEL_CONFIG["drop_path_rate"])
    parser.add_argument("--amp", action="store_true", default=TRAIN_CONFIG["amp"], help="Use mixed precision on CUDA.")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=TRAIN_CONFIG["max_train_samples"],
        help="Debug limit; 0 means full split.",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=TRAIN_CONFIG["max_val_samples"],
        help="Debug limit; 0 means full split.",
    )
    return parser.parse_args(argv)


def build_loaders(args):
    """构建训练和验证 DataLoader。

    dataset/train 需要是 ImageFolder 结构：
        train/
            class_a/*.jpg
            class_b/*.jpg

    这里用分层切分，保证每个类别都会尽量同时出现在训练集和验证集中。
    """
    train_dir = Path(args.train_dir)
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    base_dataset = ImageFolder(train_dir)
    if len(base_dataset) == 0:
        raise RuntimeError(f"No images found under {train_dir}")

    if not 0 <= args.val_split < 1:
        raise ValueError("--val-split must be in [0, 1).")

    # 先在未增强的数据集上拿到 targets，再按类别切分索引。
    train_indices, val_indices = stratified_split_indices(
        base_dataset.targets,
        val_split=args.val_split,
        seed=args.seed,
    )
    # max_*_samples 只用于快速调试；正式训练保持 0 即使用全部样本。
    train_indices = limit_indices(train_indices, args.max_train_samples, args.seed)
    val_indices = limit_indices(val_indices, args.max_val_samples, args.seed + 1)

    # 训练集使用随机裁剪/翻转增强；验证集使用稳定的 resize + center crop。
    train_dataset = Subset(
        ImageFolder(train_dir, transform=get_transforms(args.img_size, train=True)),
        train_indices,
    )
    val_dataset = (
        Subset(ImageFolder(train_dir, transform=get_transforms(args.img_size, train=False)), val_indices)
        if val_indices
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        if val_dataset is not None
        else None
    )
    return train_loader, val_loader, base_dataset.classes


def make_scaler(enabled):
    """创建 AMP 梯度缩放器，兼容不同 PyTorch 版本。"""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, criterion, optimizer, device, amp_enabled, scaler):
    """训练一个 epoch，返回平均 loss 和 accuracy。"""
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # autocast 只有在 CUDA + --amp 时才会真正启用；CPU 下保持普通 float32。
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = reduce_logits(model(images))
            loss = criterion(outputs, labels)

        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        correct += accuracy(outputs.detach(), labels)
        total += batch_size

    return loss_meter.avg, correct / total if total else 0.0


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    """验证/测试循环，不计算梯度，同时统计混淆矩阵。"""
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = reduce_logits(model(images))
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        correct += (preds == labels).sum().item()
        total += batch_size
        update_confusion_matrix(matrix, preds.cpu(), labels.cpu())

    return loss_meter.avg, correct / total if total else 0.0, matrix


def save_checkpoint(state, paths):
    """同一份 checkpoint 可同时保存为通用文件名和带时间戳的归档文件。"""
    for path in paths:
        path = Path(path)
        ensure_dir(path.parent)
        torch.save(state, path)


def main(argv=None):
    """训练主流程。"""
    args = parse_args(argv)
    set_seed(args.seed)

    device = get_device(args.device)
    amp_enabled = args.amp and device.type == "cuda"
    train_loader, val_loader, class_names = build_loaders(args)

    # 每次训练建立独立 run 目录，避免覆盖历史曲线和配置。
    run_name = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.model}"
    run_dir = ensure_dir(Path(args.runs_dir) / run_name)
    weights_dir = ensure_dir(args.weights_dir)

    # num_classes 直接由数据集类别数决定，避免模型输出维度写死。
    model = create_model(
        args.model,
        num_classes=len(class_names),
        img_size=args.img_size,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        drop_path_rate=args.drop_path_rate,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = make_scaler(amp_enabled)

    start_epoch = 1
    best_score = -1.0
    history = []

    if args.resume:
        # 恢复训练时不仅加载模型，也恢复优化器、调度器和历史曲线。
        checkpoint = torch_load(args.resume, map_location=device)
        model.load_state_dict(checkpoint.get("model_state", checkpoint))
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_score = float(checkpoint.get("best_score", best_score))
        history = list(checkpoint.get("history", []))

    # 保存类别顺序非常重要：预测时 index -> class_name 必须和训练时一致。
    class_indices = {name: index for index, name in enumerate(class_names)}
    config = {
        "args": vars(args),
        "class_names": class_names,
        "class_indices": class_indices,
        "device": str(device),
        "num_parameters": count_parameters(model),
        "mean": DEFAULT_MEAN,
        "std": DEFAULT_STD,
    }
    save_json(config, run_dir / "config.json")
    save_json(class_indices, run_dir / "class_indices.json")

    # best/last 方便日常调用；带 run_name 的文件方便保留每次实验结果。
    best_path = weights_dir / "best.pth"
    last_path = weights_dir / "last.pth"
    run_best_path = weights_dir / f"{run_name}_best.pth"
    run_last_path = weights_dir / f"{run_name}_last.pth"

    print(f"Device: {device}")
    print(f"Classes: {class_names}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader) if val_loader else 0}")
    print(f"Run dir: {run_dir}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    since = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            amp_enabled,
            scaler,
        )

        val_loss = None
        val_acc = None
        if val_loader is not None:
            val_loss, val_acc, _ = evaluate(model, val_loader, criterion, device, len(class_names))

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": lr,
        }
        history.append(row)

        # 有验证集时以 val_acc 选 best；没有验证集时退回 train_acc。
        score = val_acc if val_acc is not None else train_acc
        is_best = score >= best_score
        if is_best:
            best_score = score

        state = {
            "epoch": epoch,
            "model": args.model,
            "img_size": args.img_size,
            "num_classes": len(class_names),
            "class_names": class_names,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": best_score,
            "history": history,
            "config": config,
        }
        save_checkpoint(state, [last_path, run_last_path])

        if is_best:
            save_checkpoint(state, [best_path, run_best_path])

        # 每个 epoch 都落盘，训练中断时也能看到已经跑出的曲线。
        write_history_csv(history, run_dir / "history.csv")
        plot_history(history, run_dir)

        elapsed = time.time() - epoch_start
        val_msg = f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}" if val_loss is not None else ""
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
            f"{val_msg} lr={lr:.6g} time={elapsed:.1f}s"
        )

    if val_loader is not None and best_path.exists():
        # 训练结束后用 best 权重重新评估一次，生成最终验证混淆矩阵。
        checkpoint = torch_load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        val_loss, val_acc, val_matrix = evaluate(model, val_loader, criterion, device, len(class_names))
        plot_confusion_matrix(val_matrix, class_names, run_dir / "val_confusion_matrix.png", "Validation Confusion Matrix")
        save_json({"val_loss": val_loss, "val_acc": val_acc}, run_dir / "best_val_metrics.json")

    total_time = time.time() - since
    print(f"Done. Best score: {best_score:.4f}. Total time: {total_time:.1f}s")
    print(f"Weights: {best_path}, {last_path}")
    print(f"Run outputs: {run_dir}")


if __name__ == "__main__":
    main()
