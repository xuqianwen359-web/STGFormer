
"""
R_Drop_util.py

功能：实现R-Drop（Regularized Dropout）模块

主要组件：
1. RDrop - R-Drop模块
2. compute_kl_loss - 计算KL散度损失

使用场景：
- 用于替换传统的dropout，增强模型的正则化效果
- 通过对同一输入进行两次前向传播并计算KL散度来提高模型的鲁棒性
- 减少模型的过拟合风险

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
from torch.nn import functional as F


# %% 计算KL散度损失
def compute_kl_loss(p, q, pad_mask=None):
    """
    计算KL散度损失

    参数:
        p: torch.Tensor - 第一个分布的logits
        q: torch.Tensor - 第二个分布的logits
        pad_mask: torch.Tensor - 掩码，用于排除填充部分的损失计算

    返回:
        torch.Tensor - 双向KL散度损失
    """
    # 计算 KL(p || q)
    p_loss = F.kl_div(
        F.log_softmax(p, dim=-1),
        F.softmax(q, dim=-1),
        reduction='none'
    )

    # 计算 KL(q || p)
    q_loss = F.kl_div(
        F.log_softmax(q, dim=-1),
        F.softmax(p, dim=-1),
        reduction='none'
    )

    # 如果提供了掩码，应用掩码
    if pad_mask is not None:
        p_loss = p_loss.masked_fill_(pad_mask, 0.0)
        q_loss = q_loss.masked_fill_(pad_mask, 0.0)

    # 计算平均损失
    p_loss = p_loss.sum() / p_loss.size(0)
    q_loss = q_loss.sum() / q_loss.size(0)

    return (p_loss + q_loss) / 2


# %% R-Drop模块
class RDrop(nn.Module):
    """
    R-Drop模块

    参数:
        dropout_rate: float - Dropout率，默认为 0.1

    功能:
        实现R-Drop正则化，通过对同一输入进行两次前向传播并计算KL散度来增强模型的鲁棒性
    """

    def __init__(self, dropout_rate=0.1):
        super().__init__()
        # Dropout层
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        """
        前向传播方法

        参数:
            x: torch.Tensor - 输入张量

        返回:
            torch.Tensor - 经过dropout处理的张量
        """
        return self.dropout(x)


# %% 测试代码
###============================ 初始化参数 ============================
channels = 22  # EEG 通道数
samples = 1000  # 样本点数


###============================ 主函数 ============================
def main():
    """
    测试 RDrop 模块的输入输出形状
    """
    # 创建随机输入，形状为 [batch_size, channels, height, width]
    input = torch.randn(32, 32, 1, 15)
    # 创建 RDrop 模型
    rdrop = RDrop(
        dropout_rate=0.1,  # Dropout率
    )
    # 前向传播两次
    output1 = rdrop(input)
    output2 = rdrop(input)
    # 打印输出形状
    print('==============================================================')
    print('Input shape:', input.shape)
    print('Output1 shape:', output1.shape)
    print('Output2 shape:', output2.shape)


if __name__ == "__main__":
    main()

