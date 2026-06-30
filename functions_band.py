"""
functions.py

功能：包含模型训练、验证和评估的核心函数

主要函数：
1. reset_parameters - 重置模型参数
2. validate_model - 验证模型性能
3. train_with_cross_validate - 带交叉验证的两阶段模型训练策略（准确率优先版本）
"""

import os
import copy
import torch
import numpy as np
from dataLoad.preprocess import cross_validate
from utils.R_Drop_util import compute_kl_loss

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
import datetime


# %% 模型参数重置（保留接口，当前主要靠 load_state_dict 真正重置）
def reset_parameters(model):
    if hasattr(model, 'reset_parameters'):
        model.reset_parameters()


# %% 将 dataset 转成 numpy，便于 fold 内增强
def dataset_to_numpy(dataset):
    xs = []
    ys = []
    for x, y in dataset:
        if torch.is_tensor(x):
            xs.append(x.detach().cpu().numpy())
        else:
            xs.append(np.array(x))

        if torch.is_tensor(y):
            ys.append(int(y.detach().cpu().item()))
        else:
            ys.append(int(y))

    X = np.stack(xs, axis=0).astype(np.float32)
    Y = np.array(ys, dtype=np.int64)
    return X, Y


# %% EEG 数据增强（只在训练 fold 内使用）
def augment_eeg(X):
    """
    X shape: (N, C, T)
    """
    jitter = np.random.uniform(-0.05, 0.05, size=X.shape).astype(np.float32)
    scale = np.random.uniform(0.9, 1.1, size=(X.shape[0], X.shape[1], 1)).astype(np.float32)
    noise = np.random.normal(0, 0.01, size=X.shape).astype(np.float32)
    return X * scale + jitter + noise


# %% 模型验证函数
def validate_model(model, dataset, device, losser, batch_size=128, n_calsses=4):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    loss_val = 0.0
    correct_num = 0.0
    confusion_val = np.zeros((n_calsses, n_calsses), dtype=np.int32)
    cnn_correct = 0
    trans_correct = 0

    gate_eeg_list = []
    gate_trans_list = []

    model.eval()
    with torch.no_grad():
        for inputs, target in loader:
            inputs = inputs.to(device)
            target = target.to(device)

            output = model(inputs)

            if isinstance(output, tuple):
               logits = output[0]
            else:
               logits = output

            # ================== 新增：统计两个分支准确率和门控权重 ==================
            cnn_pred = torch.argmax(model.last_out_eeg, dim=1)
            trans_pred = torch.argmax(model.last_out_trans, dim=1)
            cnn_correct += torch.sum(cnn_pred == target).item()
            trans_correct += torch.sum(trans_pred == target).item()
            gate_eeg_list.append(model.last_weight_eeg.mean().item())
            gate_trans_list.append(model.last_weight_trans.mean().item())
            # ======================================================================

            loss = losser(logits, target)

            loss_val += loss.detach().item()
            correct_num += torch.sum(torch.argmax(logits, dim=1) == target).item()

            y_true = target.detach().cpu().numpy()
            y_pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
            confusion_val += confusion_matrix(
                y_true,
                y_pred,
                labels=list(range(n_calsses))
            )

    loss_val = loss_val / max(len(loader), 1)
    accuracy_val = correct_num / max(len(dataset), 1)

    cnn_acc = cnn_correct / max(len(dataset), 1)
    trans_acc = trans_correct / max(len(dataset), 1)

    branch_metrics = {
       "cnn_acc": float(cnn_acc),
       "trans_acc": float(trans_acc),
       "gate_eeg": float(np.mean(gate_eeg_list)) if len(gate_eeg_list) > 0 else None,
       "gate_trans": float(np.mean(gate_trans_list)) if len(gate_trans_list) > 0 else None
   }

    print(
    "Branch Acc | CNN: %.4f | Trans: %.4f" %
    (branch_metrics["cnn_acc"], branch_metrics["trans_acc"])
     )

    print(
    "Gate Mean | EEG: %.4f | Trans: %.4f" %
    (branch_metrics["gate_eeg"], branch_metrics["gate_trans"])
     )

    return loss_val, accuracy_val, confusion_val, branch_metrics
    


# %% 准确率优先的两阶段训练策略   
def train_with_cross_validate(model_name, subject, frist_epochs, eary_stop_epoch, second_epochs, kfolds, batch_size,
                              device, X_train, Y_train, model, losser, model_savePath, n_calsses):
    os.makedirs(model_savePath, exist_ok=True)

    log_write = open(os.path.join(model_savePath, "log.txt"), "w", encoding="utf-8")
    log_write.write('\nTraining on subject ' + str(subject) + '\n')

    best_acc_list = []
    avg_eval_acc = 0.0

    # 保存初始模型参数，保证每个 fold 从同一起点开始
    initial_model_state = copy.deepcopy(model.state_dict())

    # k-fold
    for kfold, (train_dataset, valid_dataset) in enumerate(cross_validate(X_train, Y_train, kfolds)):
        info = 'Subject_{}_fold_{}:'.format(subject, kfold)
        print(info)
        log_write.write(info + '\n')

        print(len(train_dataset), len(valid_dataset))
        log_write.write(f"Train size: {len(train_dataset)}\tValid size: {len(valid_dataset)}\n")

        # ===== 每个 fold 都恢复到相同初始化 =====
        model.load_state_dict(copy.deepcopy(initial_model_state))
        model.to(device)

        # ===== 只增强当前 fold 的训练集 =====
        train_X_np, train_Y_np = dataset_to_numpy(train_dataset)

        # # ===== 在这里加数据增强（只作用当前fold）=====
        # train_X_aug = augment_eeg(train_X_np)
        #
        # train_X_fold = np.concatenate([train_X_np, train_X_aug], axis=0).astype(np.float32)
        # train_Y_fold = np.concatenate([train_Y_np, train_Y_np], axis=0).astype(np.int64)
        #
        # train_dataset_aug = TensorDataset(
        #     torch.tensor(train_X_fold, dtype=torch.float32),
        #     torch.tensor(train_Y_fold, dtype=torch.long)
        # )

        # =====================================================
        # 暂时关闭数据增强
        # dual-band 输入下原 augment_eeg 不再适用
        # =====================================================

        train_X_aug = augment_eeg(train_X_np)

        train_X_fold = np.concatenate([train_X_np, train_X_aug], axis=0).astype(np.float32)
        train_Y_fold = np.concatenate([train_Y_np, train_Y_np], axis=0).astype(np.int64)

        train_dataset_aug = TensorDataset(
            torch.tensor(train_X_fold, dtype=torch.float32),
            torch.tensor(train_Y_fold, dtype=torch.long)
        )
        # 验证集不增强
        train_dataloader = DataLoader(train_dataset_aug, batch_size=batch_size, shuffle=True, drop_last=False)
        valid_dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        # 优化器：更贴近 EISATC 论文
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=1e-3
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=frist_epochs,
            eta_min=1e-5
        )

        # =========================
        # 第一阶段：训练 + 验证 + 准确率优先早停
        # =========================
        best_acc_kfold = 0.0
        best_acc_kfold_loss = np.inf   # 在 best acc 下记录最小 loss
        best_loss_kfold = np.inf       # 仅用于日志显示
        best_loss_kfold_acc = 0.0
        mini_loss = None
        remaining_epoch = eary_stop_epoch

        best_model_stage1 = copy.deepcopy(model.state_dict())
        best_branch_metrics = None

        for iter in range(frist_epochs):
            loss_train = 0.0
            accuracy_train = 0.0

            model.train()
            for inputs, target in train_dataloader:
                inputs = inputs.to(device)
                target = target.to(device)

                optimizer.zero_grad()

                # R-Drop
                output1 = model(inputs)
                output2 = model(inputs)

                loss_ce1 = losser(output1, target)
                loss_ce2 = losser(output2, target)
                loss_kl = compute_kl_loss(output1, output2)

                loss = (
                        (loss_ce1 + loss_ce2) / 2.0
                        + 0.1 * loss_kl
                )

                loss.backward()
                optimizer.step()

                accuracy_train += torch.sum(
                    torch.argmax(output1, dim=1) == target,
                    dtype=torch.float32
                ).item() / len(train_dataset_aug)

                loss_train += loss.detach().item() / len(train_dataloader)

            # 验证
            loss_val, accuracy_val, confusion_val, branch_metrics = validate_model(
    model, valid_dataset, device, losser, batch_size=128, n_calsses=n_calsses
)

            # ===== 准确率优先 early stopping =====
            # 规则：
            # 1) 验证准确率更高 -> 直接更新
            # 2) 验证准确率相同且 loss 更低 -> 更新
            improved = False

            if accuracy_val > best_acc_kfold:
                improved = True
            elif accuracy_val == best_acc_kfold and loss_val < best_acc_kfold_loss:
                improved = True

            if improved:
                best_acc_kfold = accuracy_val
                best_acc_kfold_loss = loss_val

                # 同步记录“当前全局最优 loss（仅日志参考）”
                if loss_val < best_loss_kfold:
                    best_loss_kfold = loss_val
                    best_loss_kfold_acc = accuracy_val
                else:
                    best_loss_kfold_acc = accuracy_val

                best_model_stage1 = copy.deepcopy(model.state_dict())
                best_branch_metrics = copy.deepcopy(branch_metrics)
                remaining_epoch = eary_stop_epoch
            else:
                # 仅日志参考：更新最小 loss
                if loss_val < best_loss_kfold:
                    best_loss_kfold = loss_val
                    best_loss_kfold_acc = accuracy_val
                remaining_epoch -= 1

            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()

            if mini_loss is None or loss_train < mini_loss:
                mini_loss = loss_train

            info = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            info = info + '\tKfold:{0:1}\tEpoch:{1:3}\tTra_Loss:{2:.3f}\tTr_acc:{3:.3f}\tVa_Loss:{4:.3f}\tVa_acc:{5:.3f}\tMinVloss:{6:.3f}\tToacc:{7:.3f}\tMaxVacc:{8:.3f}\tToloss:{9:.3f}\tRemEpo:{10:3}\tLR:{11:.6f}'\
                .format(kfold + 1, iter, loss_train, accuracy_train, loss_val, accuracy_val,
                        best_loss_kfold, best_loss_kfold_acc, best_acc_kfold, best_acc_kfold_loss,
                        remaining_epoch, current_lr)
            print(info)
            log_write.write(info + '\n')

            if remaining_epoch <= 0:
                break

        avg_eval_acc += float(best_acc_kfold)
        best_acc_list.append(float(best_acc_kfold))

        info = f'Early stopping at Epoch {iter}, and save the best model according to validation accuracy.'
        print(info)
        log_write.write(info + '\n')

        # 恢复第一阶段最佳模型
        model.load_state_dict(best_model_stage1)

        # 保存模型
        file_name = '{}_sub{}_fold{}_acc{:.4f}.pth'.format(model_name, subject, kfold, float(best_acc_kfold))
        print(file_name)
        save_obj = {
    "model_state_dict": model.state_dict(),
    "subject": subject,
    "fold": kfold,
    "best_acc": float(best_acc_kfold),
    "branch_metrics": best_branch_metrics
        }

        torch.save(save_obj, os.path.join(model_savePath, file_name))

        info = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        info = info + '\tThe model was saved successfully!'
        print(info)
        log_write.write(info + '\n')

    info = f"Avg_eval_Acc : {avg_eval_acc * 100 / kfolds:.4f}"
    print(info)
    log_write.write(info + '\n')
    log_write.close()