# =============================================
# 新训练脚本（Filter-Bank 三波段 DualBranchModel）
# 说明：
#   - 兼容 model_dual_branch_fb.py 三波段模型
#   - 支持单个受试者 / 全部 9 个受试者
#   - 保留原训练逻辑、交叉验证、early stop、batch 等
#   - 保留 .pth 保存和带准确率的 txt 文件
#   - 输入数据维度改为 (B, 3, C, T)
# =============================================

import argparse
import os
import random
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn

from dataLoad.preprocess import standardize_data  # 数据标准化
from functions import train_with_cross_validate, validate_model
from model_dual_branch_fb import DualBranchModel  # 新三波段模型
from utils.R_Drop_util import compute_kl_loss
from scipy.signal import butter, filtfilt

# ================= 1. 三波段滤波函数 =================
def bandpass_filter_eeg(data, low_freq, high_freq, fs=250, order=4):
    """
    对单个 trial 做带通滤波。

    参数:
        data: shape = (22, T)
        low_freq: 低截止频率
        high_freq: 高截止频率
        fs: 采样率
        order: Butterworth滤波器阶数

    返回:
        filtered_data: shape = (22, T)
    """
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq

    b, a = butter(order, [low, high], btype="bandpass")

    # axis=-1 表示沿时间维度滤波
    filtered_data = filtfilt(b, a, data, axis=-1)

    return filtered_data.astype(np.float32)


# ================= 2. 数据加载函数：真实三波段版本 =================
def load_data_2a_fb(data_root, subject, training, all_trials=True):
    """
    加载 BCICIV-2a 数据集，并生成三波段 Filter-Bank 输入。

    输出:
        X: shape = (trial数, 3, 22, 1750)

    注意:
        这里先保留原始7秒长度 1750。
        后面主函数里再统一截取 2~6秒，得到:
        (trial数, 3, 22, 1000)
    """

    n_channels = 22
    fs = 250

    # 先保留原始7秒，不要在这里截成4秒
    window_len = 7 * fs

    # 三个频带：mu、low beta、high beta
    bands = [
        (8, 12),
        (12, 20),
        (20, 30)
    ]

    n_bands = len(bands)
    max_trials = 288

    X = np.zeros((max_trials, n_bands, n_channels, window_len), dtype=np.float32)
    y = np.zeros((max_trials,), dtype=np.int64)

    valid_idx = 0

    filename = f"A0{subject}T.mat" if training else f"A0{subject}E.mat"
    mat = scio.loadmat(os.path.join(data_root, filename))
    a_data = mat["data"]

    for ii in range(a_data.size):
        trial_data_struct = a_data[0, ii][0, 0]

        eeg_trial = trial_data_struct[0]
        trial_start = trial_data_struct[1]
        trial_label = trial_data_struct[2]
        artifacts = trial_data_struct[5]

        for t in range(trial_start.size):
            if artifacts[t] != 0 and not all_trials:
                continue

            start = int(trial_start[t])
            end = start + window_len

            # 原始 trial: (22, 1750)
            trial_signal = eeg_trial[start:end, :n_channels].T.astype(np.float32)

            # 真实三波段滤波
            for b_idx, (low, high) in enumerate(bands):
                X[valid_idx, b_idx, :, :] = bandpass_filter_eeg(
                    trial_signal,
                    low_freq=low,
                    high_freq=high,
                    fs=fs,
                    order=4
                )

            y[valid_idx] = int(trial_label[t])
            valid_idx += 1

    X = X[:valid_idx]
    y = y[:valid_idx]

    return X, y
# ================= 2. 固定随机种子 =================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================= 3. 查找已保存模型 =================
def find_saved_fold_models(model_dir, model_name, subject):
    return sorted(model_dir.glob(f"{model_name}_sub{subject}_fold*_acc*.pth"))


# ================= 4. 主函数 =================
def main():
    parser = argparse.ArgumentParser(description="Train DualBranchModel (FB) on BCICIV-2a.")
    parser.add_argument("--data_root", type=str, default=r"D:\xqw\STGFormer\data", help="BCICIV-2a MAT 数据目录")
    parser.add_argument("--subject", type=int, default=1, help="单个受试者编号")
    parser.add_argument("--all_subjects", action="store_true", help="运行所有 9 个受试者")
    parser.add_argument("--kfolds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--first_epochs", type=int, default=100)
    parser.add_argument("--second_epochs", type=int, default=200)
    parser.add_argument("--early_stop", type=int, default=150)
    parser.add_argument("--seed", type=int, default=20230520)
    parser.add_argument("--save_dir", type=str, default="saved_models_fb/DualBranch_fb")
    args = parser.parse_args()

    # 固定随机种子
    set_seed(args.seed)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 确定被试
    subjects = list(range(1, 10)) if args.all_subjects else [args.subject]
    # subjects = [1]
    subjects = list(range(1, 10))

    # 创建保存目录
    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    all_subject_acc = []

    for subject in subjects:
        print("\n" + "=" * 80)
        print(f"Subject {subject}")

        # 每个被试单独目录
        subject_dir = save_root / f"sub{subject}"
        subject_dir.mkdir(parents=True, exist_ok=True)

        # ================= 数据加载 =================
        X_train, y_train = load_data_2a_fb(args.data_root, subject, training=True)
        X_test, y_test = load_data_2a_fb(args.data_root, subject, training=False)

        # 2-6s 截取
        fs = 250
        t1, t2 = int(2*fs), int(6*fs)
        X_train = X_train[:, :, :, t1:t2]
        X_test = X_test[:, :, :, t1:t2]

        # 标签从 1-4 -> 0-3
        y_train -= 1
        y_test -= 1

        print("========== Data Check After Preprocess ==========")
        print("X_train shape:", X_train.shape)
        print("X_test shape:", X_test.shape)
        print("y_train unique:", np.unique(y_train, return_counts=True))
        print("y_test unique:", np.unique(y_test, return_counts=True))
        print("===============================================")

        # ================= 数据标准化 =================
        # =========================
        # 三频带分别标准化
        # =========================

        for band in range(3):
            X_train[:, band, :, :], X_test[:, band, :, :] = standardize_data(
                X_train[:, band, :, :].copy(),
                X_test[:, band, :, :].copy(),
                channels=X_train.shape[2]
            )

        n_chans = X_train.shape[2]
        n_samples = X_train.shape[3]
        n_classes = int(np.max(y_train)) + 1
        print(f"Train: {X_train.shape}, Test: {X_test.shape}, classes: {n_classes}")

        # ================= 5. 创建模型 =================
        model = DualBranchModel(
            eeg_chans=n_chans,
            samples=n_samples,
            n_classes=n_classes,
            dropout_rate=0.3
        ).to(device)

        losser = nn.CrossEntropyLoss()

        # ================= 6. 训练模型 =================
        train_with_cross_validate(
            model_name="DualBranch_fb",
            subject=subject,
            frist_epochs=args.first_epochs,
            eary_stop_epoch=args.early_stop,
            second_epochs=args.second_epochs,
            kfolds=args.kfolds,
            batch_size=args.batch_size,
            device=device,
            X_train=X_train,
            Y_train=y_train,
            model=model,
            losser=losser,
            model_savePath=str(subject_dir).replace("\\","/"),
            n_calsses=n_classes
        )

        # ================= 7. 测试模型 =================
        test_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long)
        )
        fold_paths = find_saved_fold_models(subject_dir, "DualBranch_fb", subject)
        if not fold_paths:
            print("No fold models found to evaluate.")
            continue

        fold_acc = []
        for pth in fold_paths:
            eval_model = DualBranchModel(
                eeg_chans=n_chans,
                samples=n_samples,
                n_classes=n_classes,
                dropout_rate=0.5
            ).to(device)
            eval_model.load_state_dict(torch.load(pth, map_location=device))
            _, acc, _ = validate_model(eval_model, test_dataset, device, losser, batch_size=128, n_calsses=n_classes)
            fold_acc.append(float(acc))

        mean_acc = float(np.mean(fold_acc))
        std_acc = float(np.std(fold_acc))
        all_subject_acc.append(mean_acc)
        test_acc_info = f"Test Acc (avg over folds): {mean_acc*100:.2f}% +- {std_acc*100:.2f}%"
        print(test_acc_info)

        # 保存带准确率文件
        acc_file = subject_dir / f"avg_acc_{mean_acc:.4f}.txt"
        with open(acc_file, "w") as f:
            f.write(test_acc_info + "\n")

        # 保存 log
        log_file = os.path.join(str(subject_dir), "log.txt")
        with open(log_file, "a") as f:
            f.write(test_acc_info + "\n")

    # ================= 8. 所有受试者整体结果 =================
    if len(all_subject_acc) > 1:
        overall_mean = np.mean(all_subject_acc)
        overall_std = np.std(all_subject_acc)
        overall_info = f"Overall mean (subjects): {overall_mean*100:.2f}% +- {overall_std*100:.2f}%"
        print("\n" + "=" * 80)
        print(overall_info)
        overall_file = save_root / f"overall_acc_{overall_mean:.4f}.txt"
        with open(overall_file, "w") as f:
            f.write(overall_info + "\n")
        # 写入每个 subject log
        for subject in subjects:
            subject_dir = save_root / f"sub{subject}"
            log_file = os.path.join(str(subject_dir), "log.txt")
            with open(log_file, "a") as f:
                f.write(overall_info + "\n")


if __name__ == "__main__":
    main()