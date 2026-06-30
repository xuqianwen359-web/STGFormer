# =============================================
# 新模型评估脚本（使用 MAT 格式数据，避免 MNE 库）
# 功能：训练新模型并在 BCICIV-2a 数据集上测试
# =============================================

# 导入必要的库
import argparse  # 处理命令行参数
import os  # 操作系统相关
import random  # 随机数生成
from pathlib import Path  # 路径操作

import numpy as np  # 科学计算库
import scipy.io as scio  # 用于加载MAT格式文件
import torch  # 深度学习框架
import torch.nn as nn  # 神经网络层
from torch.nn import functional as F

# 导入自己写的模块
from dataLoad.preprocess import standardize_data  # 数据标准化
from functions_band import train_with_cross_validate, validate_model  # 训练和验证函数
from model_band import My_Model  # 新模型
from utils.R_Drop_util import compute_kl_loss  # R-Drop的KL散度损失计算


# 加载BCICIV-2a数据集（MAT格式）
def load_data_2a(data_path, subject, training, all_trials=True):
    """
    加载BCICIV-2a数据集（MAT格式）

    功能：
        基于被试相关的方法加载和划分数据集
        使用与原始竞赛相同的训练和测试数据划分
        训练数据：session 1中的288×9个试次
        测试数据：session 2中的288×9个试次

    参数:
        data_path: string - 数据集路径
                   数据集BCI Competition IV-2a可在以下网址获取：
                   http://bnci-horizon-2020.eu/database/data-sets
        subject: int - 被试编号 [1, .. ,9]
        training: bool - 如果为True，加载训练数据；如果为False，加载测试数据
        all_trials: bool - 如果为True，加载所有试次；如果为False，忽略有伪迹的试次

    返回:
        data_return: 数据，形状为 (试次数, 通道数, 时间点)
        class_return: 标签，形状为 (试次数,)
    """
    # 定义运动想象试次的参数
    n_channels = 22  # 通道数
    n_tests = 6 * 48  # 试次数（6个运行，每个运行48个试次）
    window_Length = 7 * 250  # 时间窗口长度（7秒，250Hz采样率）

    # 初始化返回数组
    class_return = np.zeros(n_tests)  # 标签
    data_return = np.zeros((n_tests, n_channels, window_Length))  # 数据

    NO_valid_trial = 0  # 有效试次计数

    # 加载MAT文件
    if training:
        # 加载训练数据文件
        a = scio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
    else:
        # 加载测试数据文件
        a = scio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')

    a_data = a['data']  # 获取数据

    # 遍历数据结构
    for ii in range(0, a_data.size):
        a_data1 = a_data[0, ii]
        a_data2 = [a_data1[0, 0]]
        a_data3 = a_data2[0]
        a_X = a_data3[0]  # EEG数据
        a_trial = a_data3[1]  # 试次开始位置
        a_y = a_data3[2]  # 标签
        a_artifacts = a_data3[5]  # 伪迹标记

        # 遍历每个试次
        for trial in range(0, a_trial.size):
            # 如果有伪迹且不使用所有试次，跳过
            if (a_artifacts[trial] != 0 and not all_trials):
                continue

            # 提取试次数据（时间窗口）
            # 转置是因为原始数据格式是 (时间点, 通道)，我们需要 (通道, 时间点)
            data_return[NO_valid_trial, :, :] = np.transpose(
                a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length), :22])

            # 保存标签
            class_return[NO_valid_trial] = int(a_y[trial])

            # 有效试次计数加1
            NO_valid_trial += 1

    # 返回有效试次的数据和标签
    return data_return[0:NO_valid_trial, :, :], class_return[0:NO_valid_trial]


# 固定随机种子，确保结果可复现
def set_seed(seed):
    # 固定 Python 随机数
    random.seed(seed)
    # 固定 NumPy 随机数
    np.random.seed(seed)
    # 固定 PyTorch 随机数
    torch.manual_seed(seed)
    # 如果有 GPU，也固定 GPU 的随机数
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 找到保存的模型文件
def find_saved_fold_models(model_dir, model_name, subject):
    # 寻找符合模式的文件：模型名_被试号_折数_准确率.pth
    return sorted(model_dir.glob("%s_sub%d_fold*_acc*.pth" % (model_name, subject)))



# 主函数
def main():
    # 1. 解析命令行参数
    # 创建一个参数解析器
    parser = argparse.ArgumentParser(description="Evaluate new model on BCICIV-2a (MAT).")
    # 数据集根目录（必须提供）
    parser.add_argument("--data_root", type=str, default=r"D:\xqw\STGFormer\data", help="Path to BCICIV_2a_mat folder.")
    # 被试编号，默认为 1
    parser.add_argument("--subject", type=int, default=1, help="Subject id in [1..9].")
    # 是否运行所有 9 个被试
    parser.add_argument("--all_subjects", action="store_true", help="Run subjects 1..9.")
    # 交叉验证折数，默认为 5
    parser.add_argument("--kfolds", type=int, default=5)
    # 批次大小，默认为 64（最优参数）
    parser.add_argument("--batch_size", type=int, default=64)
    # 第一阶段训练轮数，默认为 100（最优参数）
    parser.add_argument("--first_epochs", type=int, default=100)
    # 早停轮数，默认为 150（最优参数）
    parser.add_argument("--early_stop", type=int, default=150)
    # 第二阶段训练轮数，默认为 200（第一阶段的2倍）
    parser.add_argument("--second_epochs", type=int, default=200)
    # 随机种子，默认为 20230520
    parser.add_argument("--seed", type=int, default=20230520)
    # 模型保存目录，默认为 saved_models_new
    parser.add_argument("--save_dir", type=str, default="saved_models_new/exp23_band_dual_view")
    # 解析参数
    args = parser.parse_args()

    # 2. 准备工作
    # 固定随机种子
    set_seed(args.seed)
    # 选择设备：有 GPU 用 GPU，否则用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 3. 确定要训练的被试
    # 如果指定了 --all_subjects，就训练 1-9 所有被试
    # 否则只训练指定的被试
    #subjects = list(range(1, 10)) if args.all_subjects else [args.subject]
    subjects = list(range(1, 10))
    # 模型名称
    model_name = "New-Model"

    # 4. 创建保存目录
    save_root = Path(args.save_dir)
    # 创建目录，如果不存在的话
    save_root.mkdir(parents=True, exist_ok=True)

    # 用来保存所有被试的准确率
    all_subject_acc = []

    # 5. 逐个训练被试
    for subject in subjects:
        print("\n" + "=" * 80)
        print("Subject %d" % subject)
        # 为每个被试创建单独的保存目录
        subject_dir = save_root / ("sub%d" % subject)
        # 创建目录，如果不存在的话
        subject_dir.mkdir(parents=True, exist_ok=True)

        # 6. 准备数据路径
        data_path = args.data_root
        # 确保路径以 / 结尾
        if not data_path.endswith('/') and not data_path.endswith('\\'):
            data_path += '/'

        # 7. 加载数据
        # 加载训练数据和标签
        X_train, y_train = load_data_2a(data_path, subject, training=True)
        # 加载测试数据和标签
        X_test, y_test = load_data_2a(data_path, subject, training=False)

        # 8. 数据预处理
        fs = 250  # 采样率 250Hz
        t1 = int(2 * fs)  # 开始时间点：2秒
        t2 = int(6 * fs)  # 结束时间点：6秒
        # 只取 2-6 秒的数据（运动想象最有效的时间段）
        X_train = X_train[:, :, t1:t2]
        X_test = X_test[:, :, t1:t2]
        # 标签从 1-4 调整为 0-3（PyTorch 要求从 0 开始）
        y_train = y_train - 1
        y_test = y_test - 1
        print("========== Data Check After Preprocess ==========")
        print("X_train shape:", X_train.shape)
        print("X_test shape:", X_test.shape)
        print("y_train unique:", np.unique(y_train, return_counts=True))
        print("y_test unique:", np.unique(y_test, return_counts=True))
        print("===============================================")

        # # 9. 数据增强
        # # 对训练数据进行增强，增加数据多样性
        # def augment_eeg(X):
        #     # 时间抖动
        #     jitter = np.random.uniform(-0.05, 0.05, size=X.shape)
        #     # 幅度缩放
        #     scale = np.random.uniform(0.9, 1.1, size=(X.shape[0], X.shape[1], 1))
        #     # 噪声添加
        #     noise = np.random.normal(0, 0.01, size=X.shape)
        #     return X * scale + jitter + noise
        #
        # # 应用数据增强
        # X_train_augmented = augment_eeg(X_train)
        # # 将原始数据和增强数据合并
        # X_train = np.concatenate([X_train, X_train_augmented], axis=0)
        # y_train = np.concatenate([y_train, y_train], axis=0)

        # 10. 数据标准化
        # 对每个通道分别标准化
        X_train, X_test = standardize_data(X_train.copy(), X_test.copy(), channels=X_train.shape[1])

        # 10. 统计数据信息
        n_chans = X_train.shape[1]  # 通道数
        n_samples = X_train.shape[2]  # 每个样本的时间点数量
        n_classes = int(np.max(y_train)) + 1  # 类别数
        print("Train: %s, Test: %s, classes: %d" % (str(X_train.shape), str(X_test.shape), n_classes))

        # 11. 创建模型
        # 初始化新模型，使用最优参数
        model = My_Model(
            eeg_chans=n_chans,
            samples=n_samples,
            n_classes=n_classes,
            dropout_rate=0.3  # 使用统一的 dropout 率
        ).to(device)
        # 选择损失函数：交叉熵损失
        losser = nn.CrossEntropyLoss()

        # 12. 训练模型
        # 使用改进的两阶段训练策略
        train_with_cross_validate(
            model_name=model_name,  # 模型名称
            subject=subject,  # 被试编号
            frist_epochs=args.first_epochs,  # 第一阶段训练轮数
            eary_stop_epoch=args.early_stop,  # 早停轮数
            second_epochs=args.second_epochs,  # 第二阶段训练轮数
            kfolds=args.kfolds,  # 交叉验证折数
            batch_size=args.batch_size,  # 批次大小
            device=device,  # 设备
            X_train=X_train,  # 训练数据
            Y_train=y_train,  # 训练标签
            model=model,  # 模型
            losser=losser,  # 损失函数
            model_savePath=str(subject_dir).replace("\\", "/"),  # 模型保存路径
            n_calsses=n_classes,  # 类别数
        )

        # 13. 测试模型
        # 准备测试数据集
        test_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),  # 测试数据
            torch.tensor(y_test, dtype=torch.long),  # 测试标签
        )
        # 找到所有保存的模型文件
        fold_paths = find_saved_fold_models(subject_dir, model_name, subject)
        if not fold_paths:
            print("No fold models found to evaluate. Check training logs and save_dir.")
            continue

        # 14. 评估每个折的模型
        fold_acc = []
        for pth in fold_paths:
            # 加载模型，使用相同的dropout率
            eval_model = My_Model(
                eeg_chans=n_chans,
                samples=n_samples,
                n_classes=n_classes,
                dropout_rate=0.3  # 使用统一的 dropout 率
            ).to(device)
            eval_model.load_state_dict(torch.load(pth, map_location=device))
            # 验证模型
            _, acc, _ = validate_model(eval_model, test_dataset, device, losser, batch_size=128, n_calsses=n_classes)
            # 记录准确率
            fold_acc.append(float(acc))

        # 15. 计算平均准确率和标准差
        mean_acc = float(np.mean(fold_acc))  # 平均准确率
        std_acc = float(np.std(fold_acc))  # 准确率标准差
        all_subject_acc.append(mean_acc)  # 保存这个被试的准确率
        # 打印结果
        test_acc_info = "Test Acc (avg over folds): %.2f%% +- %.2f%%" % (mean_acc * 100, std_acc * 100)
        print(test_acc_info)
        # ================== 新增：保存带准确率名字的文件 ==================
        acc_str = "%.4f" % mean_acc  # 比如 0.6143
        acc_file = subject_dir / f"avg_acc_{acc_str}.txt"

        with open(acc_file, "w") as f:
            f.write(test_acc_info + "\n")
        # ================================================================
        # 写入日志文件
        log_file = os.path.join(str(subject_dir), "log.txt")
        with open(log_file, "a") as f:
            f.write(test_acc_info + "\n")

    # 16. 如果训练了多个被试，计算整体平均值
    if len(all_subject_acc) > 1:
        overall_mean = np.mean(all_subject_acc)  # 注意这里不乘100
        overall_std = np.std(all_subject_acc)

        overall_info = "Overall mean (subjects): %.2f%% +- %.2f%%" % (overall_mean * 100, overall_std * 100)

        print("\n" + "=" * 80)
        print(overall_info)

        # ================== 新增：保存带准确率名字 ==================
        overall_acc_str = "%.4f" % overall_mean
        overall_file = save_root / f"overall_acc_{overall_acc_str}.txt"

        with open(overall_file, "w") as f:
            f.write(overall_info + "\n")
        # ==========================================================

        # 写入每个 subject 的 log（你原来的逻辑）
        for subject in subjects:
            subject_dir = save_root / ("sub%d" % subject)
            log_file = os.path.join(str(subject_dir), "log.txt")
            with open(log_file, "a") as f:
                f.write(overall_info + "\n")


# 如果直接运行这个文件，就执行 main 函数
if __name__ == "__main__":
    main()

# python run_new_model_mat.py --data_root "data/BCICIV_2a_mat" --subject 1