# =============================================
# 新模型评估脚本（针对 DualBranchModel）
# 功能：训练 DualBranchModel，并在 BCICIV-2a 数据集上测试
#
# 这个文件主要完成 5 件事：
# 1. 读取 BCICIV-2a 的 MAT 数据
# 2. 截取运动想象有效时间窗 2s~6s
# 3. 对数据做标准化
# 4. 使用 5 折交叉验证训练 DualBranchModel
# 5. 加载每一折保存好的模型，在测试集上评估并保存结果
# =============================================

import argparse
import os
import random
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn
from torch.nn import functional as F

# 标准化函数：对 EEG 数据进行通道标准化
from dataLoad.preprocess import standardize_data

# train_with_cross_validate：训练函数，里面完成 k 折训练、早停、模型保存
# validate_model：测试/验证函数，用于计算测试集准确率等指标
from functions import train_with_cross_validate, validate_model

# 导入你当前要跑的新模型 DualBranchModel
from model_dual_branch_fb import DualBranchModel

# R-Drop 工具函数，目前本文件里没有直接使用，但 functions.py 里可能会用到
from utils.R_Drop_util import compute_kl_loss


def load_data_2a(data_path, subject, training, all_trials=True):
    """
    加载 BCI Competition IV 2a 的 MAT 格式数据。

    参数说明：
        data_path:
            数据集所在文件夹路径，例如：
            D:\\xqw\\STGFormer\\data

        subject:
            受试者编号，范围是 1~9。
            subject=1 对应 A01T.mat / A01E.mat
            subject=2 对应 A02T.mat / A02E.mat
            以此类推。

        training:
            True  表示加载训练 session，即 A0xT.mat
            False 表示加载测试 session，即 A0xE.mat

        all_trials:
            True  表示保留所有 trial，包括带 artifact 标记的 trial
            False 表示跳过 artifact trial

    返回：
        data_return:
            EEG 数据，shape = (trial数量, 22, 1750)
            其中 22 是 EEG 通道数，1750 = 7秒 × 250Hz

        class_return:
            标签，shape = (trial数量,)
            原始标签是 1,2,3,4，后面会减 1 变成 0,1,2,3
    """

    # BCICIV-2a 使用 22 个 EEG 通道
    n_channels = 22

    # 每个 session 有 6 个 run，每个 run 有 48 个 trial
    # 所以理论上一共 288 个 trial
    n_tests = 6 * 48

    # 原始每个 trial 截取 7 秒，采样率 250Hz
    # 所以每个 trial 有 1750 个时间点
    window_Length = 7 * 250

    # 初始化标签数组
    class_return = np.zeros(n_tests)

    # 初始化 EEG 数据数组
    # shape = (288, 22, 1750)
    data_return = np.zeros((n_tests, n_channels, window_Length))

    # 有效 trial 计数器
    NO_valid_trial = 0

    # 根据 training 参数决定读取训练文件还是测试文件
    if training:
        # 训练文件，例如 A01T.mat
        a = scio.loadmat(data_path + f"A0{subject}T.mat")
    else:
        # 测试文件，例如 A01E.mat
        a = scio.loadmat(data_path + f"A0{subject}E.mat")

    # 取出 MAT 文件中的 data 字段
    a_data = a['data']

    # 遍历 data 结构中的每一段 run
    for ii in range(a_data.size):
        a_data1 = a_data[0, ii]
        a_data2 = [a_data1[0, 0]]
        a_data3 = a_data2[0]

        # a_X: 连续 EEG 数据，原始 shape 通常是 (时间点, 通道)
        a_X = a_data3[0]

        # a_trial: 每个 trial 的起始采样点
        a_trial = a_data3[1]

        # a_y: 每个 trial 对应的标签，原始为 1~4
        a_y = a_data3[2]

        # a_artifacts: artifact 标记，非 0 表示该 trial 可能有伪迹
        a_artifacts = a_data3[5]

        # 遍历当前 run 中的每个 trial
        for trial in range(a_trial.size):

            # 如果 all_trials=False，并且当前 trial 有 artifact，则跳过
            if (a_artifacts[trial] != 0 and not all_trials):
                continue

            # 截取 trial 数据：
            # 原始 a_X 是 (时间点, 通道)
            # 这里转置成 (通道, 时间点)
            data_return[NO_valid_trial, :, :] = np.transpose(
                a_X[
                    int(a_trial[trial]):(int(a_trial[trial]) + window_Length),
                    :22
                ]
            )

            # 保存标签
            class_return[NO_valid_trial] = int(a_y[trial])

            # 有效 trial 数量 +1
            NO_valid_trial += 1

    # 返回实际有效 trial
    return data_return[:NO_valid_trial, :, :], class_return[:NO_valid_trial]


def set_seed(seed):
    """
    固定随机种子，保证实验尽可能可复现。

    注意：
        深度学习中即使设置了随机种子，
        GPU、cuDNN、Dropout 等仍然可能导致少量波动。
    """

    # 固定 Python 自带 random
    random.seed(seed)

    # 固定 numpy 随机数
    np.random.seed(seed)

    # 固定 PyTorch CPU 随机数
    torch.manual_seed(seed)

    # 如果使用 GPU，也固定 CUDA 随机数
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_saved_fold_models(model_dir, model_name, subject):
    """
    查找某个受试者保存下来的所有 fold 模型。

    例如保存文件名可能是：
        DualBranchModel_sub1_fold0_acc0.7132.pth
        DualBranchModel_sub1_fold1_acc0.6950.pth

    参数：
        model_dir:
            当前受试者的模型保存文件夹，例如：
            saved_models_new/exp31_all_dualbranch_model/sub1

        model_name:
            模型名字，这里是 DualBranchModel

        subject:
            受试者编号

    返回：
        排序后的模型路径列表。
    """

    return sorted(model_dir.glob(f"{model_name}_sub{subject}_fold*_acc*.pth"))


def main():
    """
    主函数。

    整体流程：
        1. 读取命令行参数
        2. 设置随机种子
        3. 选择运行设备 GPU/CPU
        4. 选择跑单个受试者还是九个受试者
        5. 加载数据
        6. 截取 2~6 秒
        7. 标准化
        8. 创建 DualBranchModel
        9. 训练
        10. 测试
        11. 保存结果
    """

    # 创建参数解析器
    parser = argparse.ArgumentParser(description="Evaluate DualBranchModel on BCICIV-2a")

    # 数据集根目录
    parser.add_argument(
        "--data_root",
        type=str,
        default="/root/autodl-tmp/STGFormer/data"
    )

    # 默认跑第几个受试者
    # 如果不加 --all_subjects，就只跑这个 subject
    parser.add_argument(
        "--subject",
        type=int,
        default=1
    )

    # 是否跑所有 9 个受试者
    # 命令行加 --all_subjects 时，这个参数为 True
    parser.add_argument(
        "--all_subjects",
        action="store_true"
    )

    # 交叉验证折数，默认 5 折
    parser.add_argument(
        "--kfolds",
        type=int,
        default=5
    )

    # batch size
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64
    )

    # 第一阶段训练 epoch 数
    parser.add_argument(
        "--first_epochs",
        type=int,
        default=100
    )

    # 早停 patience
    parser.add_argument(
        "--early_stop",
        type=int,
        default=80
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout_rate", type=float, default=0.3)
    parser.add_argument("--trans_loss_weight", type=float, default=0.03)

    # 第二阶段训练 epoch 数
    parser.add_argument(
        "--second_epochs",
        type=int,
        default=200
    )

    # 随机种子
    parser.add_argument(
        "--seed",
        type=int,
        default=20230520
    )

    # 保存路径
    # 你以后每做一个新实验，只需要改这里的文件夹名字
    parser.add_argument(
        "--save_dir",
        type=str,
        default="saved_models_new/exp60_all_new_fb_数据增强S&R加打印kappa"
    )

    # 解析上面所有参数
    args = parser.parse_args()

    # 固定随机种子............
    set_seed(args.seed)

    # 自动选择设备
    # 如果有 NVIDIA GPU 并且 CUDA 可用，就用 cuda


    # 否则用 cpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ============================================================
    # 选择跑几个受试者
    # ============================================================
    '''根据运行时指令选择跑哪个人
       []里面是几号就跑哪个人
       9个人全跑'''

    #subjects = list(range(1, 10)) if args.all_subjects else [args.subject]
    #subjects = [1]
    subjects = list(range(1, 10))

    # 模型名字
    # 保存模型文件时会用到这个名字
    model_name = "DualBranchModel"

    # 创建实验保存总目录
    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    # 用来记录每个受试者的平均准确率
    all_subject_acc = []

    # ============================================================
    # 开始逐个受试者训练
    # ============================================================
    for subject in subjects:

        print("\n" + "=" * 80)
        print(f"Subject {subject}")

        # 当前受试者的保存文件夹
        # 例如 saved_models_new/exp31_all_dualbranch_model/sub1
        subject_dir = save_root / f"sub{subject}"
        subject_dir.mkdir(parents=True, exist_ok=True)

        # 处理数据路径，确保最后有 / 或 \
        data_path = args.data_root
        if not data_path.endswith('/') and not data_path.endswith('\\'):
            data_path += '/'

        # ========================================================
        # 第一步：加载训练集和测试集
        # ========================================================
        # training=True 读取 A0xT.mat
        X_train, y_train = load_data_2a(data_path, subject, training=True)

        # training=False 读取 A0xE.mat
        X_test, y_test = load_data_2a(data_path, subject, training=False)

        # ========================================================
        # 第二步：截取 2~6 秒运动想象窗口
        # ========================================================
        # 采样率 250Hz
        fs = 250

        # 2 秒对应第 500 个采样点
        t1 = int(2 * fs)

        # 6 秒对应第 1500 个采样点
        t2 = int(6 * fs)

        # 截取数据：
        # 原始 trial 是 7 秒，即 1750 个点
        # 这里只保留 2~6 秒，即 1000 个点
        X_train = X_train[:, :, t1:t2]
        X_test = X_test[:, :, t1:t2]

        # 原始标签是 1,2,3,4
        # PyTorch CrossEntropyLoss 要求标签从 0 开始
        # 所以变成 0,1,2,3
        y_train = y_train - 1
        y_test = y_test - 1

        # 打印数据检查信息
        print("========== Data Check After Preprocess ==========")
        print("X_train shape:", X_train.shape)
        print("X_test shape:", X_test.shape)
        print("y_train unique:", np.unique(y_train, return_counts=True))
        print("y_test unique:", np.unique(y_test, return_counts=True))
        print("===============================================")

        # ========================================================
        # 第三步：标准化
        # ========================================================
        # standardize_data 会根据训练集统计量对训练集和测试集进行标准化
        # 注意：不能用测试集统计量标准化训练集，否则会数据泄露
        X_train, X_test = standardize_data(
            X_train.copy(),
            X_test.copy(),
            channels=X_train.shape[1]
        )

        # 统计模型需要的输入信息
        n_chans = X_train.shape[1]      # EEG 通道数，BCI2a 是 22
        n_samples = X_train.shape[2]    # 时间点数，这里是 1000
        n_classes = int(np.max(y_train)) + 1  # 类别数，这里是 4

        print(f"Train: {X_train.shape}, Test: {X_test.shape}, classes: {n_classes}")

        # ========================================================
        # 第四步：创建 DualBranchModel
        # ========================================================
        model = DualBranchModel(
            eeg_chans=n_chans,
            samples=n_samples,
            n_classes=n_classes,
            dropout_rate=args.dropout_rate
        ).to(device)

        # 损失函数：多分类交叉熵
        losser = nn.CrossEntropyLoss()

        # ========================================================
        # 第五步：训练模型
        # ========================================================
        # train_with_cross_validate 内部会完成：
        #   1. 把训练集划分为 k 折
        #   2. 每一折训练一个模型
        #   3. 早停
        #   4. 保存每一折最优模型 pth
        # ========================================================
        train_with_cross_validate(
            model_name=model_name,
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
            model_savePath=str(subject_dir).replace("\\", "/"),
            n_calsses=n_classes,
            lr=args.lr,
            trans_loss_weight=args.trans_loss_weight

        )

        # ========================================================
        # 第六步：准备测试集 TensorDataset
        # ========================================================
        test_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long)
        )

        # ========================================================
        # 第七步：查找刚才保存的每一折模型
        # ========================================================
        fold_paths = find_saved_fold_models(subject_dir, model_name, subject)

        if not fold_paths:
            print("No fold models found for evaluation.")
            continue

        # 保存每一折在测试集上的准确率
        fold_acc = []
        fold_kappa = []

        # ========================================================
        # 第八步：逐折加载模型并测试
        # ========================================================
        for pth in fold_paths:

            # 重新创建一个模型结构
            # 注意：这里的结构必须和训练时完全一致
            eval_model = DualBranchModel(
                eeg_chans=n_chans,
                samples=n_samples,
                n_classes=n_classes,
                dropout_rate=args.dropout_rate
            ).to(device)

            # 加载该 fold 保存
            checkpoint = torch.load(pth, map_location=device)

            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                eval_model.load_state_dict(checkpoint["model_state_dict"])
            else:
                eval_model.load_state_dict(checkpoint)

            # 在测试集上评估（注意：这里应使用刚加载的 eval_model 和 test_dataset）
            loss_val, accuracy_val, confusion_val, branch_metrics, kappa_val = validate_model(
                eval_model, test_dataset, device, losser, batch_size=128, n_calsses=n_classes
            )

            # 从 branch_metrics 提取各个指标
            final_acc = accuracy_val
            cnn_acc = branch_metrics["cnn_acc"]
            trans_acc = branch_metrics["trans_acc"]
            gate_eeg_mean = branch_metrics["gate_eeg"]
            gate_trans_mean = branch_metrics["gate_trans"]

            # 打印或保存
            print(
              f"Gate Mean | EEG: {gate_eeg_mean:.4f} | Trans: {gate_trans_mean:.4f}"
             )
            print(
              f"Branch Acc | CNN: {cnn_acc:.4f} | Trans: {trans_acc:.4f}"
             )
            print(f"Kappa: {kappa_val:.4f}")
            # 记录该 fold 准确率
            fold_acc.append(float(final_acc))
            fold_kappa.append(float(kappa_val))

        # ========================================================
        # 第九步：计算当前受试者 5 折平均准确率和标准差
        # ========================================================
        mean_acc = float(np.mean(fold_acc))
        std_acc = float(np.std(fold_acc))
        mean_kappa = float(np.mean(fold_kappa))
        std_kappa = float(np.std(fold_kappa))

        # 保存当前受试者平均准确率
        all_subject_acc.append(mean_acc)

        # 打印当前受试者最终测试结果
        print(
            f"Test Acc (avg over folds): "
            f"{mean_acc * 100:.2f}% +- {std_acc * 100:.2f}%"
        )
        print(
            f"Kappa (avg over folds): "
            f"{mean_kappa:.4f} +- {std_kappa:.4f}"
        )

        # ========================================================
        # 第十步：保存当前受试者结果
        # ========================================================
        # 保存一个带准确率名字的 txt，方便你之后快速看结果
        acc_file = subject_dir / f"avg_acc_{mean_acc:.4f}.txt"

        with open(acc_file, "w") as f:
            f.write(
                f"Test Acc (avg over folds): "
                f"{mean_acc * 100:.2f}% +- {std_acc * 100:.2f}%\n"
            )
            f.write(
                f"Kappa (avg over folds): "
                f"{mean_kappa:.4f} +- {std_kappa:.4f}\n"
            )

        # 同时写入 log.txt
        log_file = os.path.join(str(subject_dir), "log.txt")

        with open(log_file, "a") as f:
            f.write(
                f"Test Acc (avg over folds): "
                f"{mean_acc * 100:.2f}% +- {std_acc * 100:.2f}%\n"
            )
            f.write(
                f"Kappa (avg over folds): "
                f"{mean_kappa:.4f} +- {std_kappa:.4f}\n"
            )

    # ============================================================
    # 如果跑的是多个受试者，则计算 9 人整体平均结果
    # ============================================================
    if len(all_subject_acc) > 1:

        overall_mean = np.mean(all_subject_acc)
        overall_std = np.std(all_subject_acc)

        overall_info = (
            f"Overall mean (subjects): "
            f"{overall_mean * 100:.2f}% +- {overall_std * 100:.2f}%"
        )

        print(f"\n{overall_info}")

        # 保存整体平均结果
        overall_file = save_root / f"overall_acc_{overall_mean:.4f}.txt"

        with open(overall_file, "w") as f:
            f.write(overall_info + "\n")


# Python 文件入口
# 直接运行本文件时，会执行 main()
if __name__ == "__main__":
    main()