"""
CA_GAP_util.py

功能：实现坐标注意力（Coordinate Attention, CA）和全局平均池化（Global Average Pooling, GAP）模块

主要组件：
1. CoordinateAttention - 坐标注意力模块
2. GAP - 全局平均池化模块
3. CAGAP - 结合坐标注意力和全局平均池化的模块

使用场景：
- 用于替换TDSCN模块，对特征进行坐标级别的注意力增强
- 捕获通道间和空间维度的依赖关系
- 增强模型对重要特征的关注

依赖：
- PyTorch 深度学习框架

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


#%% 坐标注意力模块
class CoordinateAttention(nn.Module):
    """
    坐标注意力模块
    
    参数:
        in_channels: int - 输入通道数
        reduction: int - 降维因子，默认为 16
        
    功能:
        计算坐标级别的注意力权重
        增强重要通道和空间位置的特征，抑制不重要的特征
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        
        # 降维后的通道数
        self.reduce_channels = in_channels // reduction
        
        # 水平方向的全局平均池化
        self.avg_pool_h = nn.AdaptiveAvgPool2d((None, 1))
        # 垂直方向的全局平均池化
        self.avg_pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        # 共享的全连接层
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, self.reduce_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.reduce_channels),
            nn.ELU(),
        )
        
        # 水平方向的注意力输出
        self.fc_h = nn.Conv2d(self.reduce_channels, in_channels, kernel_size=1, bias=False)
        # 垂直方向的注意力输出
        self.fc_w = nn.Conv2d(self.reduce_channels, in_channels, kernel_size=1, bias=False)
        
        # Sigmoid激活函数
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, channels, height, width]
        
        返回:
            torch.Tensor - 经过坐标注意力处理后的特征
        """
        b, c, h, w = x.size()
        
        # 水平方向池化，得到 [b, c, h, 1]
        x_h = self.avg_pool_h(x)
        # 垂直方向池化，得到 [b, c, 1, w]
        x_w = self.avg_pool_w(x)
        
        # 调整维度，将水平和垂直池化结果展平为 [b, c, h] 和 [b, c, w]
        x_h = x_h.squeeze(-1)  # [b, c, h]
        x_w = x_w.squeeze(-2)  # [b, c, w]
        
        # 拼接水平和垂直池化结果，得到 [b, c, h+w]
        x_cat = torch.cat([x_h, x_w], dim=2)
        # 调整维度，得到 [b, c, h+w, 1]
        x_cat = x_cat.unsqueeze(-1)
        # 通过共享的全连接层，得到 [b, reduce_channels, h+w, 1]
        x_cat = self.fc(x_cat)
        
        # 调整维度，得到 [b, reduce_channels, h+w]
        x_cat = x_cat.squeeze(-1)
        # 分割为水平和垂直两部分
        x_h, x_w = torch.split(x_cat, [h, w], dim=2)
        # 调整维度，得到 [b, reduce_channels, h, 1] 和 [b, reduce_channels, 1, w]
        x_h = x_h.unsqueeze(-1)
        x_w = x_w.unsqueeze(-2)
        
        # 水平方向注意力，得到 [b, c, h, 1]
        x_h = self.sigmoid(self.fc_h(x_h))
        # 垂直方向注意力，得到 [b, c, 1, w]
        x_w = self.sigmoid(self.fc_w(x_w))
        
        # 应用注意力权重
        out = x * x_h * x_w
        return out


#%% 全局平均池化模块
class GAP(nn.Module):
    """
    全局平均池化模块
    
    功能:
        对特征图进行全局平均池化，将每个通道的特征压缩为一个标量
    """
    def __init__(self):
        super().__init__()
        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
    
    def forward(self, x):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, channels, height, width]
        
        返回:
            torch.Tensor - 经过全局平均池化后的特征，形状为 [batch_size, channels, 1, 1]
        """
        return self.avg_pool(x)


#%% 结合坐标注意力和全局平均池化的模块
class CAGAP(nn.Module):
    """
    结合坐标注意力和全局平均池化的模块
    
    参数:
        in_channels: int - 输入通道数
        reduction: int - 降维因子，默认为 16
        
    功能:
        先应用坐标注意力，然后进行全局平均池化
        增强重要通道和空间位置的特征，同时捕获全局信息
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        # 坐标注意力模块
        self.ca = CoordinateAttention(in_channels, reduction)
        # 全局平均池化模块
        self.gap = GAP()
    
    def forward(self, x):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, channels, height, width]
        
        返回:
            torch.Tensor - 经过坐标注意力和全局平均池化处理后的特征
        """
        # 应用坐标注意力
        x = self.ca(x)
        # 应用全局平均池化
        x = self.gap(x)
        return x


#%% 测试代码
###============================ 初始化参数 ============================
channels = 22  # EEG 通道数
samples = 1000  # 样本点数

###============================ 主函数 ============================
def main():
    """
    测试 CAGAP 模块的输入输出形状
    """
    # 创建随机输入，形状为 [batch_size, channels, height, width]
    input = torch.randn(32, 32, 1, 15)
    # 创建 CAGAP 模型
    cagap = CAGAP(
        in_channels=32,      # 输入通道数
        reduction=16,        # 降维因子
    )
    # 前向传播
    out = cagap(input)
    # 打印输出形状
    print('==============================================================')
    print('Input shape:', input.shape)
    print('Output shape:', out.shape)

if __name__ == "__main__":
    main()
