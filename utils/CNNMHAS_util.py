"""
CNNMHA_util.py

功能：实现基于 CNN 的多头部自注意力机制（CNN-based Multi-Head Self-Attention）

主要组件：
1. relative_pos_dis - 计算相对位置距离矩阵
2. CNNAttention - 基于 CNN 的自注意力模块

使用场景：
- 用于 EISATC-Fusion 模型中的自注意力部分
- 捕获 EEG 信号中的特征依赖关系
- 增强模型对重要特征的关注

依赖：
- PyTorch 深度学习框架
- einops 库用于张量重排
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

import math
import torch
from torch import nn
from einops import rearrange  # 用于张量维度重排
from util import Conv2dWithConstraint  # 带约束的卷积层


#%% 相对位置距离计算
def relative_pos_dis(height=1, weight=32):
    """
    计算相对位置距离矩阵
    
    参数:
        height: int - 高度维度的大小，默认为 1
        weight: int - 宽度维度的大小，默认为 32
    
    返回:
        dis: torch.Tensor - 相对位置距离矩阵，形状为 [height*weight, height*weight]
    
    功能:
        计算每个位置与其他所有位置之间的相对距离
        用于自注意力机制中的位置编码
    """
    # 生成坐标
    coords_h = torch.arange(height)  # 高度维度的坐标
    coords_w = torch.arange(weight)  # 宽度维度的坐标
    # 创建网格坐标，形状为 [2, height, weight]
    coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
    # 将坐标展平，形状为 [2, height*weight]
    coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
    
    if height > 1:
        # 计算相对坐标，形状为 [2, height*weight, height*weight]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        # 调整维度顺序，形状为 [height*weight, height*weight, 2]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        # 计算欧几里得距离的平方
        dis = (relative_coords[:, :, 0].float()/height) ** 2 + (relative_coords[:, :, 1].float()/weight) ** 2
    else:
        # 对于高度为 1 的情况，只计算宽度维度的相对坐标
        relative_coords = coords_flatten[1, :, None] - coords_flatten[1, None, :]  # Wh*Ww, Wh*Ww
        relative_coords = relative_coords.contiguous()  # Wh*Ww, Wh*Ww
        dis = relative_coords
    
    return dis


#%% CNN 自注意力模块
class CNNAttention(nn.Module):
    """
    基于 CNN 的自注意力模块
    
    参数:
        dim: int - 输入特征维度
        heads: int - 注意力头数，默认为 8
        dim_head: int - 每个注意力头的维度，默认为 64
        keral_size: int - 卷积核大小，默认为 3
        dropout: float - Dropout 率，默认为 0
        patch_height: int - 补丁高度，默认为 1
        patch_width: int - 补丁宽度，默认为 1
        max_norm1: float - 第一个卷积层的权重归一化最大值，默认为 1.0
        max_norm2: float - 第二个卷积层的权重归一化最大值，默认为 1.0
        device: string - 使用的设备，默认为 'cpu'
        groups: bool - 是否使用分组卷积，默认为 True
    
    功能:
        实现基于 CNN 的自注意力机制，结合相对位置编码
        捕获特征之间的依赖关系，增强模型对重要特征的关注
    """
    def __init__(self, dim, heads=8, dim_head=64, keral_size=3, dropout=0., patch_height=1, patch_width=1, max_norm1=1., max_norm2=1., device='cpu', groups=True):
        super().__init__()
        # 计算内部维度
        inner_dim = dim_head * heads
        self.heads = heads
        self.patch_width = patch_width

        # 创建 Q、K、V 投影层
        if groups:
            # 使用分组卷积，每组对应一个输入通道
            self.to_qkv = Conv2dWithConstraint(
                dim, inner_dim*3, kernel_size=(1, keral_size), 
                padding='same', bias=False, max_norm=max_norm1, groups=dim
            )
        else:
            # 使用普通卷积
            self.to_qkv = Conv2dWithConstraint(
                dim, inner_dim*3, kernel_size=(1, keral_size), 
                padding='same', bias=False, max_norm=max_norm1
            )

        # 注册缓冲区，使其随模型一起移动到设备
        # 相对位置距离矩阵
        self.register_buffer('dis', relative_pos_dis(patch_height, patch_width), persistent=False)  # n n
        # 每个注意力头的可学习参数
        self.headsita = nn.Parameter(torch.randn(heads), requires_grad=True)
        # Sigmoid 激活函数
        self.sig = nn.Sigmoid()
        # 全 1 矩阵，用于广播操作
        self.register_buffer('ones_matrix', torch.ones(patch_height*patch_width, patch_height*patch_width), persistent=False)

        # 输出处理模块
        self.to_out = nn.Sequential(
            # 卷积层，将注意力输出投影回原始维度
            Conv2dWithConstraint(inner_dim, dim, kernel_size=1, padding=0, bias=False, max_norm=max_norm2),
            nn.BatchNorm2d(dim),  # 批归一化
            nn.ELU(),  # ELU 激活函数
            nn.Dropout(p=dropout)  # Dropout 层
        )

    def forward(self, x, mode="train", smooth=1e-4):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor - 输入张量，形状为 [batch_size, channels, height, width]
            mode: string - 运行模式，"train" 或 "test"
            smooth: float - 平滑因子，防止除零错误
        
        返回:
            训练模式: 注意力处理后的特征
            测试模式: 注意力处理后的特征、注意力矩阵、原始注意力、循环注意力
        """
        # 生成 Q、K、V 向量
        qkv = self.to_qkv(x).chunk(3, dim=1)  # 将输出分成 Q、K、V 三部分
        # 重排维度，从 [batch, (heads*dim_head*3), height, width] 到 [batch, heads, (height*width), dim_head]
        q, k, v = map(lambda t: rearrange(t, 'b (g d) h w -> b g (h w) d', g=self.heads), qkv)
        
        # 计算注意力分数
        attn = torch.matmul(q, k.transpose(-1, -2))  # 矩阵乘法计算注意力分数
        # 计算 Q 和 K 的范数
        qk_norm = torch.sqrt(torch.sum(q ** 2, dim=-1)+smooth)[:, :, :, None] * torch.sqrt(torch.sum(k ** 2, dim=-1)+smooth)[:, :, None, :] + smooth
        # 归一化注意力分数
        attn = attn/qk_norm

        # 计算循环注意力
        # 生成每个注意力头的缩放因子
        f = self.ones_matrix*(self.sig(self.headsita)*(self.patch_width-1)+1)[:, None, None]
        # 计算余弦位置编码
        cycle_attn = 0.5*torch.cos(f*self.dis)+0.5  # g n n
        # 结合原始注意力和循环注意力
        attention = attn * cycle_attn[None, :, :, :]  # b g n n

        # 计算注意力加权和
        out = torch.matmul(attention, v)  # b g n d

        # 重排维度，从 [batch, heads, (height*width), dim_head] 到 [batch, (heads*dim_head), height, width]
        out = rearrange(out, 'b g (h w) d -> b (g d) h w', h=x.shape[2])
        
        # 根据模式返回不同的结果
        if mode=="train":
            return self.to_out(out)
        elif mode=="test":
            return self.to_out(out), attention, attn, cycle_attn