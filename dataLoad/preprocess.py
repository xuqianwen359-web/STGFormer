"""
preprocess.py

功能：数据预处理模块，包含数据加载、标准化和交叉验证等功能

主要函数：
1. standardize_data - 对训练集和测试集进行标准化
2. standardize_data_trans - 对训练集、测试集和迁移学习数据进行标准化
3. standardize_data_onLine2a - 对在线2a数据集进行标准化
4. get_data - 加载和处理数据集
5. cross_validate - 实现交叉验证
6. BCIC_DataLoader - 生成数据加载器

使用场景：
- 用于 EISATC-Fusion 模型的数据集处理
- 为模型训练准备标准化的输入数据
- 实现交叉验证和批量数据加载

依赖：
- PyTorch 深度学习框架
- scikit-learn 数据处理库
- LoadData 模块中的数据加载函数
"""

# 导入必要的库
import os 
import sys
# 设置路径
current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(os.path.split(current_path)[0])[0]
sys.path.append(current_path)
sys.path.append(rootPath)

import torch
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder  # 数据标准化和独热编码
from sklearn.model_selection import StratifiedKFold  # 分层交叉验证
from torch.utils.data import DataLoader, TensorDataset  # 数据加载和数据集
from LoadData import load_data_2a, Load_BCIC_2b  # 加载 BCICIV-2a 和 2b 数据集
from LoadData import load_data_LOSO  # 加载 LOSO 评估数据
from LoadData import load_data_onLine2a  # 加载在线 2a 数据集


#%% 数据标准化函数
def standardize_data(X_train, X_test, channels):
    """
    对训练集和测试集进行标准化
    
    参数:
        X_train: 训练数据，形状为 [ trials, channels, time_points ]
        X_test: 测试数据，形状为 [ trials, channels, time_points ]
        channels: 通道数
    
    返回:
        标准化后的训练数据和测试数据
    
    功能:
        对每个通道的数据分别进行标准化，使用训练集的均值和标准差
    """
    # 对每个通道分别进行标准化
    for j in range(channels):
          scaler = StandardScaler()  # 创建标准化器
          scaler.fit(X_train[:, j, :])  # 使用训练集拟合标准化器
          X_train[:, j, :] = scaler.transform(X_train[:, j, :])  # 标准化训练集
          X_test[:, j, :] = scaler.transform(X_test[:, j, :])  # 使用相同的参数标准化测试集

    return X_train, X_test

#%% 带迁移学习的数据标准化函数
def standardize_data_trans(X_train, X_test, X_train_trans, channels): 
    """
    对训练集、测试集和迁移学习数据进行标准化
    
    参数:
        X_train: 训练数据，形状为 [ trials, channels, time_points ]
        X_test: 测试数据，形状为 [ trials, channels, time_points ]
        X_train_trans: 迁移学习数据，形状为 [ trials, channels, time_points ]
        channels: 通道数
    
    返回:
        标准化后的训练数据、测试数据和迁移学习数据
    
    功能:
        对每个通道的数据分别进行标准化，使用训练集的均值和标准差
    """
    # 对每个通道分别进行标准化
    for j in range(channels):
        mean = X_train[:, j, :].mean()
        std = X_train[:, j, :].std() + 1e-6

        X_train[:, j, :] = (X_train[:, j, :] - mean) / std
        X_test[:, j, :] = (X_test[:, j, :] - mean) / std

    return X_train, X_test

#%% 在线2a数据集的标准化函数
def standardize_data_onLine2a(X_train, channels):
    """
    对在线2a数据集进行标准化
    
    参数:
        X_train: 训练数据，形状为 [ trials, channels, time_points ]
        channels: 通道数
    
    返回:
        标准化后的训练数据
    
    功能:
        对每个通道的数据分别进行标准化
    """
    # 对每个通道分别进行标准化
    for j in range(channels):
          scaler = StandardScaler()  # 创建标准化器
          scaler.fit(X_train[:, j, :])  # 使用训练集拟合标准化器
          X_train[:, j, :] = scaler.transform(X_train[:, j, :])  # 标准化训练集

    return X_train


#%% 数据加载和处理函数
def get_data(path, subject=None, LOSO=False, Transfer=False, trans_num=1, onLine_2a=False,  data_model='one_session', isStandard=True, data_type='2a'):
    """
    加载和处理数据集
    
    参数:
        path: 数据路径
        subject: 被试编号
        LOSO: 是否使用 Leave One Subject Out 评估方法
        Transfer: 是否使用迁移学习
        trans_num: 迁移学习的被试数量
        onLine_2a: 是否使用在线 2a 数据集
        data_model: 数据模型，默认为 'one_session'
        isStandard: 是否标准化数据
        data_type: 数据类型，'2a' 或 '2b'
    
    返回:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        y_test: 测试标签
        X_train_trans: 迁移学习数据
        y_train_trans: 迁移学习标签
    
    功能:
        根据不同的评估方法加载数据
        处理数据的时间窗口
        标准化数据
    """
    # 定义数据集参数
    fs = 250          # 采样率
    t1 = int(2*fs)    # 开始时间点（2秒）
    t2 = int(6*fs)    # 结束时间点（6秒）
    T = t2-t1         # MI 试次的长度（样本数或时间点）
 
    # 加载并分割数据集为训练集和测试集
    if LOSO:
        # 使用 'Leave One Subject Out' (LOSO) 评估方法加载和分割数据集
        X_train, y_train, X_test, y_test, X_train_trans, y_train_trans = load_data_LOSO(path, subject, data_model, Transfer, trans_num)
    elif onLine_2a:
        # 加载在线 2a 数据集
        X_train, y_train = load_data_onLine2a(path, data_model)
        X_test = []
        y_test = []
    else:
        # 使用被试特定（被试依赖）的方法加载和分割数据集
        # 这种方法使用与原始竞赛相同的训练和测试数据，
        # 即会话 1 中的试次用于训练，会话 2 中的试次用于测试
        path = path + 's{:}/'.format(subject)
        if data_type == '2a':
            # 加载 2a 数据集的训练集和测试集
            X_train, y_train = load_data_2a(path, subject, True)
            X_test, y_test = load_data_2a(path, subject, False)
        elif data_type == '2b':
            # 加载 2b 数据集
            load_raw_data = Load_BCIC_2b(path, subject)
            eeg_data = load_raw_data.get_epochs_train(tmin=0., tmax=4.)
            X_train, y_train = eeg_data['x_data'], eeg_data['y_labels']
            eeg_data = load_raw_data.get_epochs_test(tmin=0., tmax=4.)
            X_test, y_test = eeg_data['x_data'], eeg_data['y_labels']

    # 准备训练数据
    N_tr, N_ch, samples = X_train.shape 
    if data_type == '2a':
        # 提取时间窗口 [t1, t2) 的数据
        X_train = X_train[:, :, t1:t2]
        # 将标签从 1-4 转换为 0-3
        y_train = y_train - 1

    # 准备测试数据
    if onLine_2a == False:
        if data_type == '2a':
            # 提取时间窗口 [t1, t2) 的数据
            X_test = X_test[:, :, t1:t2]
            # 将标签从 1-4 转换为 0-3
            y_test = y_test - 1

    # 处理迁移学习数据
    if Transfer:
        # 提取时间窗口 [t1, t2) 的数据
        X_train_trans = X_train_trans[:, :, t1:t2]
        # 将标签从 1-4 转换为 0-3
        y_train_trans = y_train_trans - 1
    else:
        # 如果不使用迁移学习，返回空列表
        X_train_trans = []
        y_train_trans = []

    # 标准化数据
    if isStandard == True:
        if Transfer:
            # 标准化训练集、测试集和迁移学习数据
            X_train, X_test, X_train_trans = standardize_data_trans(X_train, X_test, X_train_trans, N_ch)
        elif onLine_2a:
            # 标准化在线 2a 数据集
            X_train = standardize_data_onLine2a(X_train, N_ch)
        else:
            # 标准化训练集和测试集
            X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return X_train, y_train, X_test, y_test, X_train_trans, y_train_trans


#%% 交叉验证函数
def cross_validate(x_data, y_label, kfold, data_seed=20230520):
    """
    实现交叉验证
    
    参数:
        x_data: 输入数据
        y_label: 标签数据
        kfold: 交叉验证的折数
        data_seed: 随机种子，用于打乱数据
    
    返回:
        生成器，每次产生一个训练数据集和验证数据集
    
    功能:
        使用分层交叉验证将数据分为训练集和验证集
        保持类别分布的比例
    """

    # 创建分层交叉验证对象，保持类别分布
    skf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=data_seed)
    
    # 遍历每个折
    for split_train_index, split_validation_index in skf.split(x_data, y_label):
        # 提取训练集和验证集
        split_train_x = x_data[split_train_index]
        split_train_y = y_label[split_train_index]
        split_validation_x = x_data[split_validation_index]
        split_validation_y = y_label[split_validation_index]

        # 转换为 PyTorch 张量
        split_train_x, split_train_y = torch.FloatTensor(split_train_x), torch.LongTensor(split_train_y).reshape(-1)
        split_validation_x, split_validation_y = torch.FloatTensor(split_validation_x), torch.LongTensor(split_validation_y).reshape(-1)
   
        # 创建数据集
        split_train_dataset = TensorDataset(split_train_x, split_train_y)
        split_validation_dataset = TensorDataset(split_validation_x, split_validation_y)
    
        # 生成数据集
        yield split_train_dataset, split_validation_dataset


#%% 数据加载器函数
def BCIC_DataLoader(x_train, y_train, batch_size=64, num_workers=1, shuffle=True):
    """
    生成批量数据加载器
    
    参数:
        x_train: 训练数据
        y_train: 训练标签
        batch_size: 批量大小，默认为 64
        num_workers: 数据加载的子进程数，默认为 1
        shuffle: 是否打乱数据，默认为 True
    
    返回:
        数据加载器对象
    
    功能:
        将数据转换为 TensorDataset 类型
        创建数据加载器，用于批量加载数据
    """
    # 将数据转换为 TensorDataset 类型
    dataset = TensorDataset(x_train, y_train)
    # 分割数据，生成 batch
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    # 函数返回值
    return dataloader

# %%
