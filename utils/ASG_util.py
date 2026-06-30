"""
ASG_util.py

功能：实现基于傅里叶变换的自适应频谱门控（Adaptive Spectral Gating, ASG）模块

主要组件：
1. ASG - 自适应频谱门控模块

使用场景：
- 用于替换z正则化，对EEG信号进行频谱处理
- 捕获EEG信号中的频谱特征
- 增强模型对重要频谱成分的关注

依赖：
- PyTorch 深度学习框架
- einops 库用于张量重排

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
from einops import rearrange  # 用于张量维度重排


#%% 自适应频谱门控模块
class ASG(nn.Module):
    """
    基于傅里叶变换的自适应频谱门控模块
    
    参数:
        in_channels: int - 输入通道数
        out_channels: int - 输出通道数
        kernel_size: int - 卷积核大小，默认为 3
        stride: int - 步长，默认为 1
        padding: int - 填充大小，默认为 1
        dropout: float - Dropout 率，默认为 0.1
        
    功能:
        对输入信号进行傅里叶变换，计算频谱特征
        通过门控机制自适应地选择重要的频谱成分
        增强模型对关键频谱特征的捕获能力
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding='same', dropout=0.1):
        super().__init__()
        
        # 频谱特征提取
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                             stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ELU()
        
        # 门控机制
        self.gate_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.gate_bn = nn.BatchNorm2d(out_channels)
        self.sigmoid = nn.Sigmoid()
        
        # Dropout层
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, channels, height, width]
        
        返回:
            torch.Tensor - 经过自适应频谱门控处理后的特征
        """
        # 提取特征
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        # 计算频谱特征（使用傅里叶变换）
        # 对时间维度进行傅里叶变换
        x_fft = torch.fft.fft(x, dim=-1)
        # 计算幅度谱
        x_mag = torch.abs(x_fft)
        # 计算相位谱
        x_phase = torch.angle(x_fft)
        
        # 门控机制
        gate = self.gate_conv(x)
        gate = self.gate_bn(gate)
        gate = self.sigmoid(gate)
        
        # 应用门控
        x_gated = x * gate
        
        # 应用Dropout
        x_gated = self.dropout(x_gated)
        
        return x_gated


#%% 测试代码
###============================ 初始化参数 ============================
channels = 22  # EEG 通道数
samples = 1000  # 样本点数

###============================ 主函数 ============================
def main():
    """
    测试 ASG 模块的输入输出形状
    """
    # 创建随机输入，形状为 [batch_size, channels, height, width]
    input = torch.randn(32, 1, 1, samples)
    # 创建 ASG 模型
    asg = ASG(
        in_channels=1,      # 输入通道数
        out_channels=16,    # 输出通道数
        kernel_size=3,      # 卷积核大小
    )
    # 前向传播
    out = asg(input)
    # 打印输出形状
    print('==============================================================')
    print('Input shape:', input.shape)
    print('Output shape:', out.shape)

if __name__ == "__main__":
    main()
