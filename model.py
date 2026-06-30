import torch
import torch.nn as nn
import torch.nn.functional as F

# 假设您原有的工具类仍然存在
from utils.TemInc_util import TemporalInception
from utils.util import LinearWithConstraint
from utils.ASG_util import ASG
from utils.CA_GAP_util import CAGAP
from utils.R_Drop_util import RDrop

# 用于计算模型参数数量
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
class MultiScaleTemporalConv(nn.Module):
    """
    Multi-scale temporal convolution.
    输入:  (B, 1, C, T)
    输出:  (B, F1, C, T)

    三个不同时间卷积核用于捕获不同时间尺度的 EEG 节律特征。
    """
    def __init__(self, in_channels=1, out_channels=16, kernel_sizes=(16, 32, 64)):
        super().__init__()

        branch_channels = out_channels

        self.branch1 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=(1, kernel_sizes[0]),
            padding='same',
            bias=False
        )

        self.branch2 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=(1, kernel_sizes[1]),
            padding='same',
            bias=False
        )

        self.branch3 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=(1, kernel_sizes[2]),
            padding='same',
            bias=False
        )

        self.fusion = nn.Conv2d(
            branch_channels * 3,
            out_channels,
            kernel_size=(1, 1),
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)

        x = torch.cat([x1, x2, x3], dim=1)
        x = self.fusion(x)
        x = self.bn(x)
        x = self.act(x)

        return x

class My_Model(nn.Module):
    def __init__(self, eeg_chans=22, samples=1000,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=4, head_dim=8, dropout_rate=0.3, n_classes=4):
        super(My_Model, self).__init__()
        self.F2 = F1 * D
        self.seq_len = samples // poolSize1 // poolSize2  # 15
        self.eeg_chans = eeg_chans
        self.samples = samples
        self.n_classes = n_classes

        # ================= 1. 强化的空间-时间前端提取器 =================
        # self.asg = ASG(in_channels=1, out_channels=F1, kernel_size=(1, kerSize), dropout=dropout_rate)asg去掉
        self.temporal_conv = MultiScaleTemporalConv(
            in_channels=1,
            out_channels=F1,
            kernel_sizes=(16,32, 64)
        )

        # 深度卷积 (Spatial Filter)
        self.conv_depth = nn.Conv2d(F1, self.F2, kernel_size=(eeg_chans, 1), groups=F1, bias=False)
        self.bn_depth = nn.BatchNorm2d(self.F2)
        self.act_depth = nn.GELU()  # [改进] 将 ELU 升级为更平滑的 GELU
        self.avgpool_depth = nn.AvgPool2d((1, poolSize1), (1, poolSize1))
        self.drop_depth = nn.Dropout2d(dropout_rate)  # 使用 Dropout2d 提高空间特征泛化

        # ================= 2. 多尺度时间 Inception =================
        self.incept_temp = nn.Sequential(
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 16), padding='same',
                      groups=self.F2, bias=False),
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 1), bias=False)
        )
        self.bn_temp = nn.BatchNorm2d(self.F2)
        self.act_temp = nn.GELU()
        self.avgpool_temp = nn.AvgPool2d((1, poolSize2), (1, poolSize2))
        self.drop_temp = RDrop(dropout_rate)

        # ================= 3. [升级] 全局 Transformer 序列建模 =================
        # 替代原有的 CNNAttention，使用更强大的 Transformer Encoder
        self.pos_encoder = nn.Parameter(torch.randn(1, self.seq_len, self.F2))  # 可学习位置编码
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.F2, nhead=heads_num, dim_feedforward=self.F2 * 4,
            dropout=dropout_rate, activation='gelu', batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)  # 2层深度

        # ================= 4. 特征融合与降维 (CAGAP) =================
        self.cagap_block = CAGAP(in_channels=self.F2 * 2, reduction=16)

        # ================= 5. 分支分类器 =================
        # EEG 分支分类器
        self.flatten = nn.Flatten()
        self.classifier_eeg = LinearWithConstraint(self.F2 * self.seq_len, n_classes, max_norm=0.5)

        # Transformer/TCN 分支分类器
        self.classifier_fusion = LinearWithConstraint(self.F2 * 2, n_classes, max_norm=0.5)

        # ================= 6. [升级] 动态特征门控融合 (Dynamic Gating) =================
        # 不再使用单一的 beta，而是让网络根据特征自己决定融合权重
        self.gate_network = nn.Sequential(
            nn.Linear(self.F2 * self.seq_len + self.F2 * 2, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # 输出两个分支的权重分布
            nn.Softmax(dim=-1)  # 保证权重之和为1
        )

    def forward(self, x, debug=False):
        """
        前向传播
        参数:
            x: 输入数据，形状为 (Batch, 1, EEG_chans, Samples) 或 (Batch, EEG_chans, Samples)
            debug: 是否打印中间输出形状
        """
        # 输入验证
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")
        
        # 输入形状处理
        if len(x.shape) == 3:
            x = x.unsqueeze(1)  # 添加通道维度
        elif len(x.shape) != 4:
            raise ValueError(f"Input shape must be (Batch, EEG_chans, Samples) or (Batch, 1, EEG_chans, Samples), got {x.shape}")
        
        if debug:
            print(f"Input shape: {x.shape}")

        # --- 第一阶段：时空特征提取 ---
        x = self.temporal_conv(x)
        if debug:
            print(f"After temporal_conv: {x.shape}")

        x = self.conv_depth(x)
        x = self.bn_depth(x)
        x = self.act_depth(x)
        x = self.avgpool_depth(x)
        x = self.drop_depth(x)
        if debug:
            print(f"After depthwise conv: {x.shape}")

        x = self.incept_temp(x)
        x = self.bn_temp(x)
        x = self.act_temp(x)
        x = self.avgpool_temp(x)
        x = self.drop_temp(x)
        if debug:
            print(f"After temporal inception: {x.shape}")
        # 此时 x shape: (Batch, F2, 1, Seq_len)

        eeg_features = x.squeeze(2)  # shape: (Batch, F2, Seq_len)
        eeg_flat = self.flatten(x)  # 用于直接分类和计算 Gate
        if debug:
            print(f"EEG features shape: {eeg_features.shape}")
            print(f"EEG flat shape: {eeg_flat.shape}")

        # --- 第二阶段：分支 1 - 原始特征直接分类 ---
        out_eeg = self.classifier_eeg(eeg_flat)
        if debug:
            print(f"EEG branch output: {out_eeg.shape}")

        # --- 第三阶段：分支 2 - Transformer 全局建模 ---
        # 准备 Transformer 输入：(Batch, Seq_len, Features)
        trans_input = eeg_features.permute(0, 2, 1)
        trans_input = trans_input + self.pos_encoder  # 添加位置编码
        if debug:
            print(f"Transformer input shape: {trans_input.shape}")

        # Transformer 全局自注意力计算
        trans_output = self.transformer_encoder(trans_input)
        msa_features = trans_output.permute(0, 2, 1).unsqueeze(2)  # 恢复 shape: (Batch, F2, 1, Seq_len)
        if debug:
            print(f"Transformer output shape: {trans_output.shape}")
            print(f"MSA features shape: {msa_features.shape}")

        # --- 第四阶段：特征融合与 CAGAP ---
        # 将原始特征与 Transformer 提取的深度特征拼接
        fusion_feature = torch.cat((x, msa_features), dim=1)  # shape: (Batch, F2*2, 1, Seq_len)
        if debug:
            print(f"Fusion feature shape: {fusion_feature.shape}")

        # CAGAP 提取通道注意力和全局特征
        fusion_global_feature = self.cagap_block(fusion_feature)  # shape: (Batch, F2*2, 1, 1)
        fusion_flat = self.flatten(fusion_global_feature)
        if debug:
            print(f"CAGAP output shape: {fusion_global_feature.shape}")
            print(f"Fusion flat shape: {fusion_flat.shape}")

        out_fusion = self.classifier_fusion(fusion_flat)
        if debug:
            print(f"Fusion branch output: {out_fusion.shape}")

        # --- 第五阶段：动态门控决策融合 (Dynamic Gating Fusion) ---
        # 将两个分支的特征拼接，输入到门控网络，计算动态权重
        gate_input = torch.cat((eeg_flat, fusion_flat), dim=1)
        gate_weights = self.gate_network(gate_input)  # shape: (Batch, 2)
        if debug:
            print(f"Gate input shape: {gate_input.shape}")
            print(f"Gate weights shape: {gate_weights.shape}")
            print(f"Sample gate weights: {gate_weights[0].detach().cpu().numpy()}")

        # 约束动态门控：
        # 让 Transformer 分支权重只在 0.05~0.20 之间变化
        # EEG 分支权重自动在 0.80~0.95 之间变化
        gate_score = gate_weights[:, 1].unsqueeze(1)

        weight_trans = 0.05 + 0.15 * gate_score
        weight_eeg = 1.0 - weight_trans

        # 最终决策 = EEG主分支 + Transformer辅助分支
        final_decision = weight_eeg * out_eeg + weight_trans * out_fusion
        if debug:
            print(f"Final decision shape: {final_decision.shape}")

        return final_decision
    
    def jit_model(self):
        """
        将模型转换为 TorchScript 格式，加速推理
        """
        # 创建一个示例输入
        dummy_input = torch.randn(1, 1, self.eeg_chans, self.samples)
        # 转换为 TorchScript
        jit_model = torch.jit.trace(self, dummy_input)
        return jit_model
    
    def summary(self):
        """
        打印模型摘要信息
        """
        print("Model Summary:")
        print("=" * 80)
        print(f"Input shape: (Batch, 1, {self.eeg_chans}, {self.samples})")
        print(f"Output shape: (Batch, {self.n_classes})")
        print(f"Sequence length after pooling: {self.seq_len}")
        print(f"Number of trainable parameters: {count_parameters(self):,}")
        print("=" * 80)
        
        # 打印模型结构
        print("Model Architecture:")
        print("1. ASG (Adaptive Spectral Gating)")
        print("2. Depthwise Convolution + BatchNorm + GELU + AvgPool")
        print("3. Temporal Inception + BatchNorm + GELU + AvgPool + RDrop")
        print("4. Transformer Encoder (2 layers)")
        print("5. Feature Fusion + CAGAP")
        print("6. Dual Classifiers (EEG + Transformer)")
        print("7. Dynamic Gating Fusion")
        print("=" * 80)