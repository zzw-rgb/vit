"""指标统计、CSV 写入和曲线绘图工具。"""

import csv
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class AverageMeter:
    """累积平均值，适合统计一个 epoch 内的平均 loss。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.total / self.count if self.count else 0.0


def reduce_logits(outputs):
    """兼容普通 ViT 输出和蒸馏 ViT 的双 head 输出。"""
    if isinstance(outputs, (tuple, list)):
        return sum(outputs) / len(outputs)
    return outputs


def accuracy(outputs, targets):
    """返回一个 batch 中预测正确的样本数。"""
    preds = outputs.argmax(dim=1)
    return (preds == targets).sum().item()


def update_confusion_matrix(matrix, preds, targets):
    """累加混淆矩阵，行是真实类别，列是预测类别。"""
    for target, pred in zip(targets.view(-1), preds.view(-1)):
        matrix[int(target), int(pred)] += 1
    return matrix


def write_history_csv(history, path):
    """把每轮训练指标写入 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow({key: row.get(key, "") for key in keys})


def write_predictions_csv(rows, path):
    """把逐图预测结果写入 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["path", "true_label", "pred_label", "confidence", "correct"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def _plot_metric(history, key_a, label_a, key_b, label_b, ylabel, title, output_path):
    """绘制单个指标图，例如 loss.png 或 accuracy.png。"""
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [row[key_a] for row in history], marker="o", label=label_a)

    if history and history[0].get(key_b) is not None:
        plt.plot(epochs, [row[key_b] for row in history], marker="o", label=label_b)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_history(history, output_dir):
    """绘制训练曲线：单独 loss/accuracy 图，以及合并 metrics 图。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not history:
        return

    _plot_metric(
        history,
        "train_loss",
        "train_loss",
        "val_loss",
        "val_loss",
        "Loss",
        "Loss Curve",
        output_dir / "loss.png",
    )
    _plot_metric(
        history,
        "train_acc",
        "train_acc",
        "val_acc",
        "val_acc",
        "Accuracy",
        "Accuracy Curve",
        output_dir / "accuracy.png",
    )

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="train_loss")
    if history[0].get("val_loss") is not None:
        axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="val_loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [row["train_acc"] for row in history], marker="o", label="train_acc")
    if history[0].get("val_acc") is not None:
        axes[1].plot(epochs, [row["val_acc"] for row in history], marker="o", label="val_acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "metrics.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(matrix, class_names, output_path, title="Confusion Matrix"):
    """把混淆矩阵保存成图片，方便观察哪些类别容易混淆。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = torch.as_tensor(matrix).cpu()
    num_classes = len(class_names)

    fig_size = max(6, num_classes * 1.1)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    threshold = matrix.max().item() / 2 if matrix.numel() else 0
    for i in range(num_classes):
        for j in range(num_classes):
            value = int(matrix[i, j].item())
            color = "white" if value > threshold else "black"
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
