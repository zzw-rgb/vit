"""统一入口。

用法：
    python main.py train ...
    python main.py test ...
    python main.py predict ...

不带子命令时默认进入 train，方便直接运行 `python main.py --epochs 1`。
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import torch
from PIL import Image

from config import DATA_CONFIG, PREDICT_CONFIG
from model import create_model
from utils.common import ensure_dir, get_device, get_transforms, save_json, torch_load
from utils.metrics import write_predictions_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source):
    """收集单张图片或目录下所有支持格式的图片。"""
    source = Path(source)
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"Image source not found: {source}")


def load_checkpoint_model(checkpoint_path, model_name, img_size, device):
    """加载预测用模型。

    优先使用 checkpoint 里记录的模型名、输入尺寸和类别名；
    命令行传入 --model 或 --img-size 时可以覆盖对应设置。
    """
    checkpoint = torch_load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        class_names = checkpoint.get("class_names") or []
        model_name = model_name or checkpoint.get("model", "tiny")
        img_size = img_size or int(checkpoint.get("img_size", 224))
        num_classes = int(checkpoint.get("num_classes", len(class_names) if class_names else 5))
        state_dict = checkpoint["model_state"]
    else:
        class_names = []
        model_name = model_name or "tiny"
        img_size = img_size or 224
        num_classes = 5
        state_dict = checkpoint

    model = create_model(model_name, num_classes=num_classes, img_size=img_size).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    if not class_names:
        # 兼容只保存 state_dict、没有类别信息的旧权重。
        class_names = [f"class_{index}" for index in range(num_classes)]

    return model, model_name, img_size, class_names


def parse_predict_args(argv=None):
    """解析预测参数。"""
    parser = argparse.ArgumentParser(description="Predict one image or a folder of images.")
    parser.add_argument("--source", default=DATA_CONFIG["predict_source"], help="Image file or image directory.")
    parser.add_argument("--checkpoint", default=PREDICT_CONFIG["checkpoint"])
    parser.add_argument("--model", default="", help="Override checkpoint model name.")
    parser.add_argument("--img-size", type=int, default=0, help="Override checkpoint image size.")
    parser.add_argument("--device", default=PREDICT_CONFIG["device"])
    parser.add_argument("--runs-dir", default=PREDICT_CONFIG["runs_dir"])
    parser.add_argument("--topk", type=int, default=PREDICT_CONFIG["topk"])
    return parser.parse_args(argv)


@torch.no_grad()
def predict(argv=None):
    """对单张图片或图片目录做推理，并把结果写入 runs/predict_*。"""
    args = parse_predict_args(argv)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run train.py first.")

    device = get_device(args.device)
    model, model_name, img_size, class_names = load_checkpoint_model(
        checkpoint_path,
        args.model,
        args.img_size,
        device,
    )
    transform = get_transforms(img_size, train=False)
    image_paths = collect_images(args.source)
    if not image_paths:
        raise RuntimeError(f"No images found in {args.source}")

    run_name = f"predict_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{model_name}"
    run_dir = ensure_dir(Path(args.runs_dir) / run_name)

    rows = []
    previews = []
    topk = max(1, min(args.topk, len(class_names)))

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        outputs = model(tensor)
        if isinstance(outputs, (tuple, list)):
            outputs = sum(outputs) / len(outputs)
        # softmax 后的最大概率作为预测置信度。
        probs = outputs.softmax(dim=1)[0]
        confs, indices = probs.topk(topk)

        best_index = int(indices[0])
        best_label = class_names[best_index]
        best_conf = float(confs[0])
        rows.append(
            {
                "path": str(image_path),
                "true_label": "",
                "pred_label": best_label,
                "confidence": f"{best_conf:.6f}",
                "correct": "",
            }
        )
        # 预览图最多放 16 张，避免目录很大时生成超大图片。
        if len(previews) < 16:
            previews.append((image.copy(), best_label, best_conf))

        print(f"{image_path}: {best_label} ({best_conf:.4f})")

    write_predictions_csv(rows, run_dir / "predictions.csv")
    save_json(
        {
            "checkpoint": str(checkpoint_path),
            "source": str(args.source),
            "model": model_name,
            "img_size": img_size,
            "classes": class_names,
            "count": len(rows),
        },
        run_dir / "predict_config.json",
    )
    save_prediction_grid(previews, run_dir / "predictions_grid.png")
    print(f"Run outputs: {run_dir}")


def save_prediction_grid(previews, output_path):
    """保存预测预览网格图。"""
    if not previews:
        return

    cols = min(4, len(previews))
    rows = (len(previews) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[axis] for axis in axes]

    flat_axes = [axis for row in axes for axis in row]
    for axis in flat_axes:
        axis.axis("off")

    for axis, (image, label, confidence) in zip(flat_axes, previews):
        axis.imshow(image)
        axis.set_title(f"{label}  {confidence:.2%}", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def print_usage():
    """打印 main.py 支持的子命令。"""
    print(
        "Usage:\n"
        "  python main.py train [train args]\n"
        "  python main.py test [test args]\n"
        "  python main.py predict [predict args]\n\n"
        "No command defaults to train, so `python main.py --epochs 1` also trains."
    )


def main(argv=None):
    """根据子命令分发到训练、测试或预测流程。"""
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0].startswith("-"):
        # 没有子命令时默认训练，保持最常用路径最短。
        from train import main as train_main

        train_main(argv)
        return

    command = argv[0].lower()
    command_args = argv[1:]

    if command in {"train", "fit"}:
        from train import main as train_main

        train_main(command_args)
    elif command in {"test", "eval", "evaluate"}:
        from test import main as test_main

        test_main(command_args)
    elif command in {"predict", "infer", "image"}:
        predict(command_args)
    elif command in {"-h", "--help", "help"}:
        print_usage()
    else:
        raise SystemExit(f"Unknown command: {command}\nRun `python main.py --help`.")


if __name__ == "__main__":
    main()
