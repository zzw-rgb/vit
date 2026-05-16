"""项目默认配置。

这里放训练、测试、预测共用的默认参数。命令行参数优先级更高：
例如 `python main.py --epochs 10` 会覆盖这里的 TRAIN_CONFIG["epochs"]。
"""


DATA_CONFIG = {
    # ImageFolder 数据集目录。
    "train_dir": "dataset/train",
    "test_dir": "dataset/test",
    # 预测默认读取的图片或图片目录。
    "predict_source": "images_test",
    # ViT 输入尺寸；需要能被 patch_size=16 整除。
    "img_size": 224,
    "num_workers": 0,
}


MODEL_CONFIG = {
    # 可选: tiny, small, base, vit_tiny, vit_small, vit_base。
    # 小数据集或 CPU 环境建议先用 tiny。
    "name": "tiny",
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.05,
}


TRAIN_CONFIG = {
    "epochs": 1,
    "batch_size": 24,
    "lr": 3e-4,
    "weight_decay": 0.05,
    "val_split": 0.2,
    "seed": 42,
    "device": "auto",
    "weights_dir": "weights",
    "runs_dir": "runs",
    "resume": "",
    # 是否启用混合精度；只有 CUDA 下才会生效。
    "amp": False,
    # 调试用采样上限；0 表示使用全部样本。
    "max_train_samples": 0,
    "max_val_samples": 0,
}


TEST_CONFIG = {
    "checkpoint": "weights/best.pth",
    "batch_size": 32,
    "seed": 42,
    "device": "auto",
    "runs_dir": "runs",
    # 调试用采样上限；0 表示使用完整测试集。
    "max_samples": 0,
}


PREDICT_CONFIG = {
    "checkpoint": "weights/best.pth",
    "device": "auto",
    "runs_dir": "runs",
    "topk": 1,
}
