"""
util.py

功能：提供各种工具类和函数，用于模型构建和训练

主要组件：
1. ReverseLayerF - 用于域适应的反向梯度层
2. Conv2dWithConstraint - 带权重约束的 2D 卷积层
3. LinearWithConstraint - 带权重约束的线性层
4. Conv1dWithConstraint - 带权重约束的 1D 卷积层

使用场景：
- 用于 EISATC-Fusion 模型中的各种层
- 为模型添加权重归一化，提高稳定性和泛化能力
- 域适应任务中的梯度反转

依赖：
- PyTorch 深度学习框架

作者: 基于 PyTorch 标准层的扩展
"""

# 导入必要的库
import torch
import torch.nn as nn
from torch.autograd import Function  # 用于自定义自动求导函数


#%% 反向梯度层
class ReverseLayerF(Function):
    """
    反向梯度层
    
    功能:
        在前向传播时保持输入不变，在反向传播时反转梯度方向
        用于域适应任务，帮助模型学习域不变特征
    """

    @staticmethod
    def forward(ctx, x, alpha):
        """
        前向传播
        
        参数:
            ctx: 上下文对象，用于存储信息供反向传播使用
            x: 输入张量
            alpha: 梯度反转的缩放因子
        
        返回:
            与输入相同的张量
        """
        ctx.alpha = alpha  # 存储 alpha 值
        return x.view_as(x)  # 返回与输入相同形状的张量

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播
        
        参数:
            ctx: 上下文对象，包含前向传播时存储的信息
            grad_output: 来自后续层的梯度
        
        返回:
            反转方向后的梯度和 None（因为 alpha 不需要梯度）
        """
        output = grad_output.neg() * ctx.alpha  # 反转梯度方向并乘以 alpha
        return output, None  # 返回反转后的梯度和 None

#%% 带约束的 2D 卷积层
class Conv2dWithConstraint(nn.Conv2d):
    """
    带权重约束的 2D 卷积层
    
    参数:
        *args: 传递给 nn.Conv2d 的位置参数
        doWeightNorm: bool - 是否使用权重归一化，默认为 True
        max_norm: float - 权重归一化的最大值，默认为 1
        **kwargs: 传递给 nn.Conv2d 的关键字参数
    
    功能:
        继承自 nn.Conv2d，添加了权重归一化功能
        确保权重的 L2 范数不超过指定的最大值
        提高模型的稳定性和泛化能力
    """
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        # 自动把 in_features 转换成 in_channels（兼容性处理）
        if 'in_features' in kwargs:
            kwargs['in_channels'] = kwargs.pop('in_features')
        # 自动把 out_features 转换成 out_channels（兼容性处理）
        if 'out_features' in kwargs:
            kwargs['out_channels'] = kwargs.pop('out_features')

        self.max_norm = max_norm  # 权重归一化的最大值
        self.doWeightNorm = doWeightNorm  # 是否使用权重归一化
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)  # 调用父类构造函数

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入张量
        
        返回:
            卷积后的输出张量
        """
        if self.doWeightNorm:
            # 使用权重归一化，确保权重的 L2 范数不超过 max_norm
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)  # 调用父类的 forward 方法

#%% 带约束的线性层
class LinearWithConstraint(nn.Linear):
    """
    带权重约束的线性层
    
    参数:
        *args: 传递给 nn.Linear 的位置参数
        doWeightNorm: bool - 是否使用权重归一化，默认为 True
        max_norm: float - 权重归一化的最大值，默认为 1
        **kwargs: 传递给 nn.Linear 的关键字参数
    
    功能:
        继承自 nn.Linear，添加了权重归一化功能
        确保权重的 L2 范数不超过指定的最大值
        初始化偏置为 0
        提高模型的稳定性和泛化能力
    """
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm  # 权重归一化的最大值
        self.doWeightNorm = doWeightNorm  # 是否使用权重归一化
        super(LinearWithConstraint, self).__init__(*args, **kwargs)  # 调用父类构造函数
        if self.bias is not None:
            self.bias.data.fill_(0.0)  # 初始化偏置为 0

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入张量
        
        返回:
            线性变换后的输出张量
        """
        if self.doWeightNorm: 
            # 使用权重归一化，确保权重的 L2 范数不超过 max_norm
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)  # 调用父类的 forward 方法

#%% 带约束的 1D 卷积层
class Conv1dWithConstraint(nn.Conv1d):
    """
    带权重约束的 1D 卷积层
    
    参数:
        *args: 传递给 nn.Conv1d 的位置参数
        doWeightNorm: bool - 是否使用权重归一化，默认为 True
        max_norm: float - 权重归一化的最大值，默认为 1
        **kwargs: 传递给 nn.Conv1d 的关键字参数
    
    功能:
        继承自 nn.Conv1d，添加了权重归一化功能
        确保权重的 L2 范数不超过指定的最大值
        提高模型的稳定性和泛化能力
    """
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        # 自动把 in_features 转换成 in_channels（兼容性处理）
        if 'in_features' in kwargs:
            kwargs['in_channels'] = kwargs.pop('in_features')
        # 自动把 out_features 转换成 out_channels（兼容性处理）
        if 'out_features' in kwargs:
            kwargs['out_channels'] = kwargs.pop('out_features')

        self.max_norm = max_norm  # 权重归一化的最大值
        self.doWeightNorm = doWeightNorm  # 是否使用权重归一化
        super(Conv1dWithConstraint, self).__init__(*args, **kwargs)  # 调用父类构造函数

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入张量
        
        返回:
            卷积后的输出张量
        """
        if self.doWeightNorm:
            # 使用权重归一化，确保权重的 L2 范数不超过 max_norm
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv1dWithConstraint, self).forward(x)  # 调用父类的 forward 方法