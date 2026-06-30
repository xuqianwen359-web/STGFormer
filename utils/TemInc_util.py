"""
TemInc_util.py

功能：实现时间 Inception 模块（Temporal Inception）

主要组件：
- TemporalInception - 时间 Inception 模块，用于多尺度特征提取

使用场景：
- 用于 EISATC-Fusion 模型中的特征提取部分
- 处理时间序列数据，如 EEG 信号
- 同时捕获不同时间尺度的特征

依赖：
- PyTorch 深度学习框架
- util.py 中的 Conv2dWithConstraint 类

作者: Guangjin Liang
版权: Copyright (C) 2023 Qufu Normal University, Guangjin Liang
许可证: Apache-2.0
"""

# 导入必要的库
import os 
import sys
# 设置路径
current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)

import torch
from torch import nn
from util import Conv2dWithConstraint  # 带约束的 2D 卷积层


#%% 时间 Inception 模块
class TemporalInception(nn.Module):
    """
    时间 Inception 模块
    
    参数:
        in_chan: int - 输入通道数，默认为 1
        kerSize_1: tuple - 第一个卷积核的大小，默认为 (1, 3)
        kerSize_2: tuple - 第二个卷积核的大小，默认为 (1, 5)
        kerSize_3: tuple - 第三个卷积核的大小，默认为 (1, 7)
        kerStr: int - 卷积步长，默认为 1
        out_chan: int - 每个分支的输出通道数，默认为 4
        pool_ker: tuple - 池化核的大小，默认为 (1, 3)
        pool_str: int - 池化步长，默认为 1
        bias: bool - 是否使用偏置，默认为 False
        max_norm: float - 权重归一化的最大值，默认为 1.0
        point_fusion: bool - 是否使用逐点卷积融合特征，默认为 True
    
    功能:
        实现时间 Inception 模块，通过多个不同大小的卷积核和池化操作
        同时捕获不同时间尺度的特征，提高模型的特征提取能力
    """
    def __init__(self, in_chan=1, kerSize_1=(1,3), kerSize_2=(1,5), kerSize_3=(1,7),
                 kerStr=1, out_chan=4, pool_ker=(1,3), pool_str=1, bias=False, max_norm=1., point_fusion=True):
        super(TemporalInception, self).__init__()
        self.point_fusion = point_fusion

        # 第一个分支：使用较小的卷积核
        self.conv1 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_1,  # 卷积核大小，(1, 3) 表示在时间维度上的卷积
            stride=kerStr,          # 步长
            padding='same',         # 填充方式，保持输出大小与输入相同
            groups=out_chan,        # 分组卷积，每组对应一个输出通道
            bias=bias,              # 是否使用偏置
            max_norm=max_norm       # 权重归一化的最大值
        )

        # 第二个分支：使用中等大小的卷积核
        self.conv2 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_2,  # 卷积核大小，(1, 5)
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        # 第三个分支：使用较大的卷积核
        self.conv3 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_3,  # 卷积核大小，(1, 7)
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        # 第四个分支：使用最大池化
        self.pool4 = nn.MaxPool2d(
            kernel_size=pool_ker,  # 池化核大小
            stride=pool_str,       # 池化步长
            padding=(round(pool_ker[0]/2+0.1)-1, round(pool_ker[1]/2+0.1)-1)  # 填充，保持输出大小
        )
        # 池化后的 1x1 卷积，用于调整通道数
        self.conv4 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=1,  # 1x1 卷积
            stride=1,
            bias=bias,
            max_norm=max_norm
        )
    
        # 逐点卷积，用于融合特征
        if point_fusion:
            self.point_conv = Conv2dWithConstraint(
                in_channels=out_chan * 4,      # 输入通道数：四个分支的输出拼接
                out_channels=in_chan,     # 输出通道数
                kernel_size=1,            # 1x1 卷积
                stride=1,                 # 步长
                bias=False                # 不使用偏置
            )

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, in_chan, height, width]
        
        返回:
            torch.Tensor - 输出张量，形状为 [batch_size, out_chan*4, height, width] 或 [batch_size, in_chan, height, width]
        """
        # 通过四个分支处理输入
        p1 = self.conv1(x)  # 第一个分支：小卷积核
        p2 = self.conv2(x)  # 第二个分支：中等卷积核
        p3 = self.conv3(x)  # 第三个分支：大卷积核
        p4 = self.conv4(self.pool4(x))  # 第四个分支：池化 + 1x1 卷积
        
        # 拼接四个分支的输出，在通道维度上
        out = torch.cat((p1, p2, p3, p4), dim=1)
        
        # 如果启用了逐点融合，通过 1x1 卷积融合特征
        if self.point_fusion:
            out = self.point_conv(out)
        
        return out
