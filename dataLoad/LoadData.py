""" 
Copyright (C) 2023 Qufu Normal University, Guangjin Liang
SPDX-License-Identifier: Apache-2.0 

Licensed under the Apache License, Version 2.0 (the "License"); you may not use
this file except in compliance with the License. You may obtain a copy of the 
License at

http://www.apache.org/licenses/LICENSE-2.0  

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR 
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License. 

Author:  Guangjin Liang

# 数据加载模块
# 功能：加载和处理BCI Competition IV数据集
# 支持的数据集：
# 1. BCICIV-2a：包含9个被试，每个被试有4个运动想象类别
# 2. BCICIV-2b：包含9个被试，每个被试有2个运动想象类别
"""

# 导入必要的库
import mne  # 用于处理EEG数据的库
import numpy as np  # 科学计算库
import scipy.io as scio  # 用于加载MAT格式文件



#%%
class Load_BCIC_2a():
    """
    加载BCI Competition IV Dataset 2a数据集的类
    
    功能：
        加载和处理BCICIV-2a数据集，支持GDF格式
        提供获取训练和测试数据的方法
    
    方法:
        get_epochs_train: 获取训练数据的时间窗口
        get_epochs_test: 获取测试数据的时间窗口
    """
    def __init__(self, data_path, persion):
        """
        初始化BCICIV-2a数据加载器
        
        参数:
            data_path: 数据路径，指向包含BCICIV-2a数据集的目录
            persion: 被试编号（字符串格式），如'1', '2'等
        """
        # 训练数据的刺激代码（对应4个运动想象类别）
        self.stimcodes_train = ('769', '770', '771', '772')  # 分别对应：左手、右手、双脚、舌头
        # 测试数据的刺激代码
        self.stimcodes_test = ('783')  # 测试数据的标记
        # 数据路径
        self.data_path = data_path
        # 被试编号
        self.persion = persion
        # 需要移除的通道（EOG眼电通道）
        self.channels_to_remove = ['EOG-left', 'EOG-central', 'EOG-right']
        # 调用父类初始化（虽然这里没有显式的父类）
        super(Load_BCIC_2a, self).__init__()

    def get_epochs_train(self, tmin=-0., tmax=2, low_freq=None, high_freq=None, baseline=None, downsampled=None):
        """
        获取训练数据的时间窗口
        
        参数:
            tmin: 开始时间（相对于刺激的时间），默认-0.0秒
            tmax: 结束时间（相对于刺激的时间），默认2.0秒
            low_freq: 低通滤波器截止频率，默认None（不滤波）
            high_freq: 高通滤波器截止频率，默认None（不滤波）
            baseline: 基线校正参数，默认None（不进行基线校正）
            downsampled: 下采样频率，默认None（不进行下采样）
        
        返回:
            包含数据、标签和采样率的字典
            - x_data:  EEG数据，形状为 (试次数, 通道数, 时间点)
            - y_labels: 标签，形状为 (试次数,)
            - fs: 采样率
        """
        # 构建训练数据文件路径
        file_to_load = 's{:}/'.format(self.persion) + 'A0' + self.persion + 'T.gdf'  # T表示训练数据
        # 加载原始数据
        raw_data = mne.io.read_raw_gdf(self.data_path + file_to_load, preload=True)
        
        # 如果指定了频率范围，应用滤波器
        if low_freq and high_freq:
            raw_data.filter(l_freq=low_freq, h_freq=high_freq)
        
        # 如果指定了下采样频率，进行下采样
        if downsampled is not None:
            raw_data.resample(sfreq=downsampled)
        
        # 获取采样率
        self.fs = raw_data.info.get('sfreq')
        
        # 从注释中提取事件
        events, event_ids = mne.events_from_annotations(raw_data)
        
        # 筛选训练相关的刺激
        stims = [value for key, value in event_ids.items() if key in self.stimcodes_train]
        
        # 提取时间窗口（epochs）
        epochs = mne.Epochs(raw_data, events, event_id=stims, tmin=tmin, tmax=tmax, event_repeated='drop',
                            baseline=baseline, preload=True, proj=False, reject_by_annotation=False)
        
        # 移除EOG通道（眼电通道）
        epochs = epochs.drop_channels(self.channels_to_remove)
        
        # 处理标签，将其从最小值开始重新编码（0-based）
        self.y_labels = epochs.events[:, -1] - min(epochs.events[:, -1])
        
        # 获取数据并转换单位（微伏）
        self.x_data = epochs.get_data() * 1e6
        
        # 构建返回字典
        eeg_data = {
            'x_data': self.x_data[:, :, :-1],  # 移除最后一个时间点
            'y_labels': self.y_labels,        # 标签
            'fs': self.fs                     # 采样率
        }
        
        return eeg_data

    def get_epochs_test(self, tmin=-0., tmax=2, low_freq=None, high_freq=None, baseline=None, downsampled=None):
        """
        获取测试数据的时间窗口
        
        参数:
            tmin: 开始时间（相对于刺激的时间），默认-0.0秒
            tmax: 结束时间（相对于刺激的时间），默认2.0秒
            low_freq: 低通滤波器截止频率，默认None（不滤波）
            high_freq: 高通滤波器截止频率，默认None（不滤波）
            baseline: 基线校正参数，默认None（不进行基线校正）
            downsampled: 下采样频率，默认None（不进行下采样）
        
        返回:
            包含数据、标签和采样率的字典
            - x_data:  EEG数据，形状为 (试次数, 通道数, 时间点)
            - y_labels: 标签，形状为 (试次数,)
            - fs: 采样率
        """
        # 构建测试数据文件路径
        file_to_load = 's{:}/'.format(self.persion) + 'A0' + self.persion + 'E.gdf'  # E表示测试数据
        # 加载原始数据
        raw_data = mne.io.read_raw_gdf(self.data_path + file_to_load, preload=True)
        
        # 加载真实标签（测试数据的标签需要从单独的MAT文件中加载）
        data_path_label = self.data_path + "true_labels/A0" + self.persion + "E.mat"
        mat_label = scio.loadmat(data_path_label)
        mat_label = mat_label['classlabel'][:, 0] - 1  # 标签从0开始
        
        # 如果指定了频率范围，应用滤波器
        if (low_freq is not None) and (high_freq is not None):
            raw_data.filter(l_freq=low_freq, h_freq=high_freq)
        
        # 如果指定了下采样频率，进行下采样
        if downsampled is not None:
            raw_data.resample(sfreq=downsampled)
        
        # 获取采样率
        self.fs = raw_data.info.get('sfreq')
        
        # 从注释中提取事件
        events, event_ids = mne.events_from_annotations(raw_data)
        
        # 筛选测试相关的刺激
        stims = [value for key, value in event_ids.items() if key in self.stimcodes_test]
        
        # 提取时间窗口（epochs）
        epochs = mne.Epochs(raw_data, events, event_id=stims, tmin=tmin, tmax=tmax, event_repeated='drop',
                            baseline=baseline, preload=True, proj=False, reject_by_annotation=False)
        
        # 移除EOG通道（眼电通道）
        epochs = epochs.drop_channels(self.channels_to_remove)
        
        # 处理标签，结合原始标签和MAT文件中的真实标签
        self.y_labels = epochs.events[:, -1] - min(epochs.events[:, -1]) + mat_label
        
        # 获取数据并转换单位（微伏）
        self.x_data = epochs.get_data() * 1e6
        
        # 构建返回字典
        eeg_data = {
            'x_data': self.x_data[:, :, :-1],  # 移除最后一个时间点
            'y_labels': self.y_labels,        # 标签
            'fs': self.fs                     # 采样率
        }
        
        return eeg_data


#%%
class Load_BCIC_2b():
    """
    加载BCI Competition IV Dataset 2b数据集的类
    
    功能：
        加载和处理BCICIV-2b数据集，支持GDF格式
        提供获取训练和测试数据的方法
    
    方法:
        get_epochs_train: 获取训练数据的时间窗口
        get_epochs_test: 获取测试数据的时间窗口
    """
    def __init__(self, data_path, persion):
        """
        初始化BCICIV-2b数据加载器
        
        参数:
            data_path: 数据路径，指向包含BCICIV-2b数据集的目录
            persion: 被试编号（字符串格式），如'1', '2'等
        """
        # 训练数据的刺激代码（对应2个运动想象类别）
        self.stimcodes_train = ('769', '770')  # 分别对应：左手、右手
        # 测试数据的刺激代码
        self.stimcodes_test = ('783')  # 测试数据的标记
        # 数据路径
        self.data_path = data_path
        # 被试编号
        self.persion = persion
        # 需要移除的通道（EOG眼电通道）
        self.channels_to_remove = ['EOG:ch01', 'EOG:ch02', 'EOG:ch03']
        # 训练会话名称
        self.train_name = ['1', '2', '3']  # 3个训练会话
        # 测试会话名称
        self.test_name = ['4', '5']  # 2个测试会话
        # 调用父类初始化（虽然这里没有显式的父类）
        super(Load_BCIC_2b, self).__init__()

    def get_epochs_train(self, tmin=-0., tmax=2, low_freq=None, high_freq=None, baseline=None, downsampled=None):
        """
        获取训练数据的时间窗口
        
        参数:
            tmin: 开始时间（相对于刺激的时间），默认-0.0秒
            tmax: 结束时间（相对于刺激的时间），默认2.0秒
            low_freq: 低通滤波器截止频率，默认None（不滤波）
            high_freq: 高通滤波器截止频率，默认None（不滤波）
            baseline: 基线校正参数，默认None（不进行基线校正）
            downsampled: 下采样频率，默认None（不进行下采样）
        
        返回:
            包含数据、标签和采样率的字典
            - x_data:  EEG数据，形状为 (试次数, 通道数, 时间点)
            - y_labels: 标签，形状为 (试次数,)
            - fs: 采样率
        """
        # 初始化数据和标签列表
        x_data = []
        y_labels = []
        
        # 遍历所有训练会话
        for session in self.train_name:
            # 构建训练数据文件路径
            file_to_load = 'data/' + 'B0{}0{}T.gdf'.format(self.persion, session)  # T表示训练数据
            # 加载原始数据
            raw_data = mne.io.read_raw_gdf(self.data_path + file_to_load, preload=True)
            
            # 加载标签文件
            data_path_label = self.data_path + 'label/' + 'B0{}0{}T.mat'.format(self.persion, session)
            mat_label = scio.loadmat(data_path_label)
            mat_label = mat_label['classlabel'][:, 0] - 1  # 标签从0开始
            
            # 如果指定了频率范围，应用滤波器
            if low_freq and high_freq:
                raw_data.filter(l_freq=low_freq, h_freq=high_freq)
            
            # 如果指定了下采样频率，进行下采样
            if downsampled is not None:
                raw_data.resample(sfreq=downsampled)
            
            # 获取采样率
            self.fs = raw_data.info.get('sfreq')
            
            # 从注释中提取事件
            events, event_ids = mne.events_from_annotations(raw_data)
            
            # 筛选训练相关的刺激
            stims = [value for key, value in event_ids.items() if key in self.stimcodes_train]
            
            # 提取时间窗口（epochs）
            epochs = mne.Epochs(raw_data, events, event_id=stims, tmin=tmin, tmax=tmax, event_repeated='drop',
                                baseline=baseline, preload=True, proj=False, reject_by_annotation=False)
            
            # 移除EOG通道（眼电通道）
            epochs = epochs.drop_channels(self.channels_to_remove)
            
            # 处理标签，将其从最小值开始重新编码（0-based）
            self.y_labels = epochs.events[:, -1] - min(epochs.events[:, -1])
            
            # 获取数据
            self.x_data = epochs.get_data()
            
            # 添加到列表中
            x_data.extend(self.x_data[:, :, :-1])  # 移除最后一个时间点
            y_labels.extend(self.y_labels)
        
        # 转换为numpy数组
        x_data = np.array(x_data)
        y_labels = np.array(y_labels)
        
        # 构建返回字典
        eeg_data = {
            'x_data': x_data,      # 数据
            'y_labels': y_labels,  # 标签
            'fs': self.fs         # 采样率
        }
        
        return eeg_data

    def get_epochs_test(self, tmin=-0., tmax=2, low_freq=None, high_freq=None, baseline=None, downsampled=None):
        """
        获取测试数据的时间窗口
        
        参数:
            tmin: 开始时间（相对于刺激的时间），默认-0.0秒
            tmax: 结束时间（相对于刺激的时间），默认2.0秒
            low_freq: 低通滤波器截止频率，默认None（不滤波）
            high_freq: 高通滤波器截止频率，默认None（不滤波）
            baseline: 基线校正参数，默认None（不进行基线校正）
            downsampled: 下采样频率，默认None（不进行下采样）
        
        返回:
            包含数据、标签和采样率的字典
            - x_data:  EEG数据，形状为 (试次数, 通道数, 时间点)
            - y_labels: 标签，形状为 (试次数,)
            - fs: 采样率
        """
        # 初始化数据和标签列表
        x_data = []
        y_labels = []
        
        # 遍历所有测试会话
        for session in self.test_name:
            # 构建测试数据文件路径
            file_to_load = 'data/' + 'B0{}0{}E.gdf'.format(self.persion, session)  # E表示测试数据
            # 加载原始数据
            raw_data = mne.io.read_raw_gdf(self.data_path + file_to_load, preload=True)
            
            # 加载标签文件
            data_path_label = self.data_path + 'label/' + 'B0{}0{}E.mat'.format(self.persion, session)
            mat_label = scio.loadmat(data_path_label)
            mat_label = mat_label['classlabel'][:, 0] - 1  # 标签从0开始
            
            # 如果指定了频率范围，应用滤波器
            if (low_freq is not None) and (high_freq is not None):
                raw_data.filter(l_freq=low_freq, h_freq=high_freq)
            
            # 如果指定了下采样频率，进行下采样
            if downsampled is not None:
                raw_data.resample(sfreq=downsampled)
            
            # 获取采样率
            self.fs = raw_data.info.get('sfreq')
            
            # 从注释中提取事件
            events, event_ids = mne.events_from_annotations(raw_data)
            
            # 筛选测试相关的刺激
            stims = [value for key, value in event_ids.items() if key in self.stimcodes_test]
            
            # 提取时间窗口（epochs）
            epochs = mne.Epochs(raw_data, events, event_id=stims, tmin=tmin, tmax=tmax, event_repeated='drop',
                                baseline=baseline, preload=True, proj=False, reject_by_annotation=False)
            
            # 移除EOG通道（眼电通道）
            epochs = epochs.drop_channels(self.channels_to_remove)
            
            # 处理标签，结合原始标签和MAT文件中的真实标签
            self.y_labels = epochs.events[:, -1] - min(epochs.events[:, -1]) + mat_label
            
            # 获取数据
            self.x_data = epochs.get_data()
            
            # 添加到列表中
            x_data.extend(self.x_data[:, :, :-1])  # 移除最后一个时间点
            y_labels.extend(self.y_labels)
        
        # 转换为numpy数组
        x_data = np.array(x_data)
        y_labels = np.array(y_labels)
        
        # 构建返回字典
        eeg_data = {
            'x_data': x_data,      # 数据
            'y_labels': y_labels,  # 标签
            'fs': self.fs         # 采样率
        }
        
        return eeg_data


#%%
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
            data_return[NO_valid_trial, :, :] = np.transpose(a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length), :22])
            
            # 保存标签
            class_return[NO_valid_trial] = int(a_y[trial])
            
            # 有效试次计数加1
            NO_valid_trial += 1

    # 返回有效试次的数据和标签
    return data_return[0:NO_valid_trial, :, :], class_return[0:NO_valid_trial]


#%%
def load_data_LOSO (data_path, subject, train_model='one_session', Transfer=False, trans_num=1): 
    """
    基于"Leave One Subject Out"(LOSO)评估方法加载和划分数据集
    LOSO用于被试无关的评估

    参数:
        data_path: string - 数据集路径
                   数据集BCI Competition IV-2a可在以下网址获取：
                   http://bnci-horizon-2020.eu/database/data-sets
        subject: int - 被试编号 [1, .. ,9]
                  这里，该被试的数据用于测试模型，其他被试的数据用于训练
        train_model: string - 训练模型类型
                   'one_session': 使用单个会话的数据
                   'two_session': 使用两个会话的数据
        Transfer: bool - 是否使用迁移学习
        trans_num: int - 迁移学习中每个类别的样本数
    
    返回:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        y_test: 测试标签
        X_train_trans: 迁移学习数据
        y_train_trans: 迁移学习标签
    """
    
    if train_model == 'one_session':
        # 初始化训练数据和标签
        X_train, y_train = [], []
        X_train_trans, y_train_trans = [], []
        
        # 遍历所有被试
        for sub in range(1, 10):
            path = data_path + 's' + str(sub) + '/'

            if (sub == subject):
                # 当前被试作为测试数据
                X_test, y_test = load_data_2a(path, sub, False)
                
                # 如果使用迁移学习
                if Transfer:
                    # 加载当前被试的训练数据作为迁移数据
                    X, y = load_data_2a(path, sub, True)
                    # 找到每个类别的索引
                    class0_idx = np.where(y == 1)
                    class1_idx = np.where(y == 2)
                    class2_idx = np.where(y == 3)
                    class3_idx = np.where(y == 4)
                    # 随机选择每个类别的样本
                    idx = np.random.randint(class0_idx[0].shape[0], size=trans_num)
                    # 构建迁移学习数据
                    X_train_trans = X[class0_idx[0][idx]]
                    y_train_trans = y[class0_idx[0][idx]]
                    X_train_trans = np.concatenate((X_train_trans, X[class1_idx[0][idx]]), axis=0)
                    y_train_trans = np.concatenate((y_train_trans, y[class1_idx[0][idx]]), axis=0)
                    X_train_trans = np.concatenate((X_train_trans, X[class2_idx[0][idx]]), axis=0)
                    y_train_trans = np.concatenate((y_train_trans, y[class2_idx[0][idx]]), axis=0)
                    X_train_trans = np.concatenate((X_train_trans, X[class3_idx[0][idx]]), axis=0)
                    y_train_trans = np.concatenate((y_train_trans, y[class3_idx[0][idx]]), axis=0)
            
            elif (X_train == []):
                # 第一个非测试被试作为初始训练数据
                X_train, y_train = load_data_2a(path, sub, True)
            
            else:
                # 后续非测试被试的数据添加到训练数据中
                X, y = load_data_2a(path, sub, True)
                X_train = np.concatenate((X_train, X), axis=0)
                y_train = np.concatenate((y_train, y), axis=0)

        return X_train, y_train, X_test, y_test, X_train_trans, y_train_trans

    if train_model == 'two_session':
        # 初始化训练数据和标签
        X_train, y_train = [], []
        
        # 遍历所有被试
        for sub in range(1, 10):
            path = data_path + 's' + str(sub) + '/'

            # 加载两个会话的数据
            X1, y1 = load_data_2a(path, sub, True)  # 第一个会话
            X2, y2 = load_data_2a(path, sub, False)  # 第二个会话
            # 合并两个会话的数据
            X = np.concatenate((X1, X2), axis=0)
            y = np.concatenate((y1, y2), axis=0)

            if (sub == subject):
                # 当前被试作为测试数据
                X_test = X
                y_test = y
            
            elif (X_train == []):
                # 第一个非测试被试作为初始训练数据
                X_train = X
                y_train = y
            
            else:
                # 后续非测试被试的数据添加到训练数据中
                X_train = np.concatenate((X_train, X), axis=0)
                y_train = np.concatenate((y_train, y), axis=0)
        
        # 初始化迁移学习数据（为空）
        X_train_trans = []
        y_train_trans = []

        return X_train, y_train, X_test, y_test, X_train_trans, y_train_trans


#%%
def load_data_onLine2a (data_path, data_model='one_session'): 
    """
    加载BCICIV-2a数据集用于在线测试
    只加载前两个类别（左手和右手）的数据

    参数:
        data_path: string - 数据集路径
                   数据集BCI Competition IV-2a可在以下网址获取：
                   http://bnci-horizon-2020.eu/database/data-sets
        data_model: string - 数据模型类型
                   'one_session': 使用单个会话的数据
                   'two_session': 使用两个会话的数据
    
    返回:
        X_train_2class: 二分类训练数据
        y_train_2class: 二分类训练标签
    """
    
    if data_model == 'one_session':
        # 初始化训练数据和标签
        X_train, y_train = [], []
        
        # 遍历所有被试
        for sub in range(1, 10):
            path = data_path + 's' + str(sub) + '/'

            if (X_train == []):
                # 第一个被试作为初始训练数据
                X_train, y_train = load_data_2a(path, sub, True)
            else:
                # 后续被试的数据添加到训练数据中
                X, y = load_data_2a(path, sub, True)
                X_train = np.concatenate((X_train, X), axis=0)
                y_train = np.concatenate((y_train, y), axis=0)

        # 提取前两个类别的数据（左手和右手）
        index1 = np.where(y_train == 1)  # 左手
        index2 = np.where(y_train == 2)  # 右手

        # 合并前两个类别的数据
        X_train_2class = np.concatenate((X_train[index1], X_train[index2]), axis=0)
        y_train_2class = np.concatenate((y_train[index1], y_train[index2]), axis=0)

        return X_train_2class, y_train_2class

    if data_model == 'two_session':
        # 初始化训练数据和标签
        X_train, y_train = [], []
        
        # 遍历所有被试
        for sub in range(1, 10):
            path = data_path + 's' + str(sub) + '/'

            # 加载两个会话的数据
            X1, y1 = load_data_2a(path, sub, True)  # 第一个会话
            X2, y2 = load_data_2a(path, sub, False)  # 第二个会话
            # 合并两个会话的数据
            X = np.concatenate((X1, X2), axis=0)
            y = np.concatenate((y1, y2), axis=0)

            if (X_train == []):
                # 第一个被试作为初始训练数据
                X_train = X
                y_train = y
            else:
                # 后续被试的数据添加到训练数据中
                X_train = np.concatenate((X_train, X), axis=0)
                y_train = np.concatenate((y_train, y), axis=0)

        # 提取前两个类别的数据（左手和右手）
        index1 = np.where(y_train == 1)  # 左手
        index2 = np.where(y_train == 2)  # 右手

        # 合并前两个类别的数据
        X_train_2class = np.concatenate((X_train[index1], X_train[index2]), axis=0)
        y_train_2class = np.concatenate((y_train[index1], y_train[index2]), axis=0)

        return X_train_2class, y_train_2class
    


