# Vision Transformer 图像分类

这是一个基于 PyTorch 的 Vision Transformer（ViT）图像分类项目。项目提供了从数据集划分、模型训练、测试评估到图片预测的完整流程，适合用于小型自定义图像分类数据集。

## 功能特点

- 从零实现 ViT 分类模型，支持 `tiny`、`small`、`base` 三种规模
- 支持 `ImageFolder` 格式数据集
- 自动按类别分层切分训练集和验证集
- 支持断点恢复训练、CUDA、混合精度训练
- 自动保存 `best.pth` 和 `last.pth` 权重
- 自动生成训练曲线、CSV 日志、混淆矩阵和预测结果
- 支持单张图片或整个目录批量预测

## 项目结构

```text
.
├── config.py                 # 默认配置
├── main.py                   # 统一入口：train / test / predict
├── train.py                  # 训练脚本
├── test.py                   # 测试脚本
├── model/
│   ├── __init__.py           # 模型工厂
│   └── vit.py                # Vision Transformer 实现
└── utils/
    ├── common.py             # 通用工具、预处理、随机种子等
    ├── metrics.py            # 指标统计、曲线绘制、混淆矩阵
    ├── mean_std.py           # 计算数据集 mean/std
    └── split_dataset.py      # 划分 train/test 数据集
```

## 环境安装

建议使用 Python 3.9 或更高版本。

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# 安装依赖
pip install torch torchvision pillow matplotlib numpy
```

如果需要使用 GPU，请根据自己的 CUDA 版本安装对应的 PyTorch 版本。

## 数据集格式

项目默认读取 `dataset/train` 和 `dataset/test`，目录需要符合 `torchvision.datasets.ImageFolder` 格式：

```text
dataset/
├── train/
│   ├── class_a/
│   │   ├── 001.jpg
│   │   └── 002.jpg
│   └── class_b/
│       ├── 001.jpg
│       └── 002.jpg
└── test/
    ├── class_a/
    │   └── 003.jpg
    └── class_b/
        └── 003.jpg
```

类别名由文件夹名决定。训练、测试和预测时会保存类别顺序，避免类别索引错位。

## 划分数据集

如果你有一个原始分类数据集，例如：

```text
animals/
├── butterfly/
├── cow/
└── sheep/
```

可以运行：

```bash
python utils/split_dataset.py --source-dir animals --target-dir dataset --train-ratio 0.9
```

默认会复制文件。如果希望移动文件，可以加上 `--move`：

```bash
python utils/split_dataset.py --source-dir animals --target-dir dataset --train-ratio 0.9 --move
```

## 计算数据集均值和标准差

如果换了新数据集，可以先计算 RGB 均值和标准差：

```bash
python utils/mean_std.py --data-dir dataset/train --img-size 224
```

然后把输出的 `mean` 和 `std` 写入 `utils/common.py` 中的 `DEFAULT_MEAN` 和 `DEFAULT_STD`。

## 训练

最简单的训练命令：

```bash
python main.py train
```

不写子命令时也会默认进入训练流程：

```bash
python main.py --epochs 10
```

常用训练参数示例：

```bash
python main.py train ^
  --train-dir dataset/train ^
  --model tiny ^
  --img-size 224 ^
  --epochs 20 ^
  --batch-size 24 ^
  --lr 3e-4 ^
  --val-split 0.2 ^
  --device auto
```

Linux/macOS 可以把上面的 `^` 换成 `\`。

可选模型：

- `tiny` / `vit_tiny`
- `small` / `vit_small`
- `base` / `vit_base`

小数据集或 CPU 环境建议先使用 `tiny` 跑通流程。

### 混合精度训练

CUDA 环境下可以开启 AMP：

```bash
python main.py train --amp
```

### 恢复训练

```bash
python main.py train --resume weights/last.pth --epochs 30
```

## 测试

训练完成后，默认使用 `weights/best.pth` 在 `dataset/test` 上测试：

```bash
python main.py test
```

也可以指定测试集和权重：

```bash
python main.py test --data-dir dataset/test --checkpoint weights/best.pth
```

测试输出会保存在 `runs/test_*` 目录中，包括：

- `test_metrics.json`：整体指标
- `predictions.csv`：逐图预测结果
- `test_confusion_matrix.png`：测试集混淆矩阵

## 预测

预测单张图片：

```bash
python main.py predict --source path/to/image.jpg --checkpoint weights/best.pth
```

预测整个目录：

```bash
python main.py predict --source images_test --checkpoint weights/best.pth --topk 1
```

预测输出会保存在 `runs/predict_*` 目录中，包括：

- `predictions.csv`：每张图片的预测标签和置信度
- `predictions_grid.png`：最多 16 张图片的预测预览
- `predict_config.json`：预测配置

## 输出文件说明

训练时会生成：

```text
weights/
├── best.pth                  # 当前最佳权重
├── last.pth                  # 最后一轮权重
└── train_*_best.pth          # 带时间戳的最佳权重归档

runs/
└── train_*/
    ├── config.json
    ├── class_indices.json
    ├── history.csv
    ├── loss.png
    ├── accuracy.png
    ├── metrics.png
    ├── best_val_metrics.json
    └── val_confusion_matrix.png
```

## 配置文件

默认参数集中在 `config.py`：

- `DATA_CONFIG`：数据路径、图片尺寸、预测输入路径
- `MODEL_CONFIG`：模型规模和 dropout 参数
- `TRAIN_CONFIG`：训练轮数、batch size、学习率、权重目录等
- `TEST_CONFIG`：测试权重、batch size、设备等
- `PREDICT_CONFIG`：预测权重、top-k、输出目录等

命令行参数优先级高于 `config.py`。例如：

```bash
python main.py train --epochs 50 --batch-size 16
```

会覆盖 `config.py` 中的默认训练轮数和 batch size。

## 常见问题

### 找不到训练集

请确认目录存在：

```text
dataset/train/class_name/*.jpg
```

并且每个类别都是一个独立文件夹。

### 输入尺寸报错

ViT 默认 `patch_size=16`，因此 `--img-size` 需要能被 16 整除，例如 `224`、`256`、`384`。

### 显存不足

可以尝试：

- 使用 `--model tiny`
- 减小 `--batch-size`
- 降低 `--img-size`
- 开启 `--amp`

### 快速检查流程

可以限制样本数量，快速确认代码能跑通：

```bash
python main.py train --epochs 1 --max-train-samples 32 --max-val-samples 16
python main.py test --max-samples 32
```
