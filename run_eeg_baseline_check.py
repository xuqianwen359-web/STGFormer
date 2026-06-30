# =============================================
# EEGNet 基线检查脚本
# 目的：检查 BCICIV-2a MAT 数据预处理是否正常
# =============================================

import os
import random
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold

from dataLoad.preprocess import standardize_data


# ================== 固定随机种子 ==================
def set_seed(seed=20230520):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================== 加载 BCICIV-2a MAT 数据 ==================
def load_data_2a(data_path, subject, training, all_trials=True):
    n_channels = 22
    n_tests = 6 * 48
    window_Length = 7 * 250

    class_return = np.zeros(n_tests)
    data_return = np.zeros((n_tests, n_channels, window_Length))

    NO_valid_trial = 0

    if training:
        a = scio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
    else:
        a = scio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')

    a_data = a['data']

    for ii in range(0, a_data.size):
        a_data1 = a_data[0, ii]
        a_data2 = [a_data1[0, 0]]
        a_data3 = a_data2[0]

        a_X = a_data3[0]
        a_trial = a_data3[1]
        a_y = a_data3[2]
        a_artifacts = a_data3[5]

        for trial in range(0, a_trial.size):
            if (a_artifacts[trial] != 0 and not all_trials):
                continue

            data_return[NO_valid_trial, :, :] = np.transpose(
                a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length), :22]
            )
            class_return[NO_valid_trial] = int(a_y[trial])
            NO_valid_trial += 1

    return data_return[0:NO_valid_trial, :, :], class_return[0:NO_valid_trial]


# ================== EEGNet 模型 ==================
class EEGNet(nn.Module):
    def __init__(self, n_classes=4, chans=22, samples=1000,
                 F1=8, D=2, F2=16, dropout_rate=0.5):
        super(EEGNet, self).__init__()

        # Block 1: Temporal Conv
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 64), padding='same', bias=False),
            nn.BatchNorm2d(F1)
        )

        # Block 2: Depthwise Spatial Conv
        self.block2 = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout_rate)
        )

        # Block 3: Separable Conv
        self.block3 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding='same',
                      groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout_rate)
        )

        # 自动计算 flatten 维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, chans, samples)
            out = self.block3(self.block2(self.block1(dummy)))
            self.flatten_dim = out.view(1, -1).shape[1]

        self.classifier = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x):
        # x: [B, 22, 1000]
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [B, 1, 22, 1000]

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.reshape(x.size(0), -1)
        x = self.classifier(x)
        return x


# ================== 训练一轮 ==================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device).float()
        y = y.to(device).long()

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


# ================== 测试 ==================
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device).float()
            y = y.to(device).long()

            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item() * x.size(0)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


# ================== 主程序 ==================
def main():
    set_seed(20230520)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data_root = r"D:\xqw\STGFormer\data"
    subject = 1
    kfolds = 5
    batch_size = 64
    epochs = 200
    lr = 0.001

    if not data_root.endswith("/") and not data_root.endswith("\\"):
        data_root += "/"

    # 1. 加载数据
    X_train, y_train = load_data_2a(data_root, subject, training=True)
    X_test, y_test = load_data_2a(data_root, subject, training=False)

    # 2. 取 2-6s
    fs = 250
    t1 = int(2 * fs)
    t2 = int(6 * fs)

    X_train = X_train[:, :, t1:t2]
    X_test = X_test[:, :, t1:t2]

    # 3. 标签 1-4 转成 0-3
    y_train = y_train - 1
    y_test = y_test - 1

    print("========== Data Check ==========")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train:", np.unique(y_train, return_counts=True))
    print("y_test :", np.unique(y_test, return_counts=True))
    print("================================")

    # 4. 标准化
    X_train, X_test = standardize_data(
        X_train.copy(),
        X_test.copy(),
        channels=X_train.shape[1]
    )

    print("After standardization:")
    print("train mean/std:", X_train.mean(), X_train.std())
    print("test mean/std :", X_test.mean(), X_test.std())

    # 5. 测试集
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # 6. 五折训练
    skf = StratifiedKFold(n_splits=kfolds, shuffle=True, random_state=20230520)

    fold_test_acc = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print("\n" + "=" * 60)
        print(f"Subject {subject} | Fold {fold + 1}/{kfolds}")

        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        train_dataset = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long)
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long)
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

        model = EEGNet(
            n_classes=4,
            chans=22,
            samples=1000,
            dropout_rate=0.5
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0
        best_state = None

        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )
            val_loss, val_acc = evaluate(
                model, val_loader, criterion, device
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict()

            if epoch % 20 == 0 or epoch == epochs - 1:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train Acc: {train_acc:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Best Val: {best_val_acc:.4f}"
                )

        # 加载当前 fold 最优模型，在测试集评估
        model.load_state_dict(best_state)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        fold_test_acc.append(test_acc)

        print(f"Fold {fold + 1} Test Acc: {test_acc:.4f}")

    mean_acc = np.mean(fold_test_acc)
    std_acc = np.std(fold_test_acc)

    print("\n" + "=" * 80)
    print(f"EEGNet Baseline Subject {subject}")
    print(f"Test Acc over folds: {mean_acc * 100:.2f}% +- {std_acc * 100:.2f}%")

    # 7. 保存结果文件
    save_dir = Path("saved_models_new/eegnet_baseline_check") / f"sub{subject}"
    save_dir.mkdir(parents=True, exist_ok=True)

    result_file = save_dir / f"eegnet_baseline_acc_{mean_acc:.4f}.txt"
    with open(result_file, "w") as f:
        f.write(f"EEGNet Baseline Subject {subject}\n")
        f.write(f"Fold Acc: {fold_test_acc}\n")
        f.write(f"Mean Acc: {mean_acc:.4f}\n")
        f.write(f"Std Acc: {std_acc:.4f}\n")

    print("Result saved to:", result_file)


if __name__ == "__main__":
    main()