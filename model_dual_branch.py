import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.util import LinearWithConstraint
from utils.CA_GAP_util import CAGAP
from utils.R_Drop_util import RDrop


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MultiScaleTemporalConv(nn.Module):
    """
    Multi-scale temporal convolution.

    Input:
        x: (B, 1, C, T)

    Output:
        x: (B, F1, C, T)
    """
    def __init__(self, in_channels=1, out_channels=16, kernel_sizes=(16, 32, 64)):
        super().__init__()

        branch_channels = out_channels

        self.branch1 = nn.Conv2d(
            in_channels, branch_channels,
            kernel_size=(1, kernel_sizes[0]),
            padding='same',
            bias=False
        )

        self.branch2 = nn.Conv2d(
            in_channels, branch_channels,
            kernel_size=(1, kernel_sizes[1]),
            padding='same',
            bias=False
        )

        self.branch3 = nn.Conv2d(
            in_channels, branch_channels,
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


class DualBranchModel(nn.Module):
    """
    Dual-Branch EEG Model

    Main idea:
        1. Shared multi-scale temporal front-end.
        2. CNN branch for local spatio-temporal rhythm extraction.
        3. Spatial Transformer branch for real electrode-level spatial dependency.
        4. CAGAP fusion.
        5. Dynamic constrained decision fusion.
    """

    def __init__(
            self,
            eeg_chans=22,
            samples=1000,
            kerSize=32,
            kerSize_Tem=4,
            F1=16,
            D=2,
            poolSize1=8,
            poolSize2=8,
            heads_num=4,
            head_dim=8,
            dropout_rate=0.3,
            n_classes=4
    ):
        super(DualBranchModel, self).__init__()

        self.F1 = F1
        self.F2 = F1 * D
        self.eeg_chans = eeg_chans
        self.samples = samples
        self.n_classes = n_classes
        self.seq_len = samples // poolSize1 // poolSize2

        # =========================================================
        # 1. Shared multi-scale temporal front-end
        # Input : (B, 1, C, T)
        # Output: (B, F1, C, T)
        # =========================================================
        self.temporal_conv = MultiScaleTemporalConv(
            in_channels=1,
            out_channels=F1,
            kernel_sizes=(16, 32, 64)
        )

        # =========================================================
        # 2. CNN local rhythm branch
        # This branch follows your original stable EEGNet-style path.
        # =========================================================
        self.conv_depth = nn.Conv2d(
            F1,
            self.F2,
            kernel_size=(eeg_chans, 1),
            groups=F1,
            bias=False
        )

        self.bn_depth = nn.BatchNorm2d(self.F2)
        self.act_depth = nn.GELU()
        self.avgpool_depth = nn.AvgPool2d((1, poolSize1), (1, poolSize1))
        self.drop_depth = nn.Dropout2d(dropout_rate)

        self.incept_temp = nn.Sequential(
            nn.Conv2d(
                self.F2,
                self.F2,
                kernel_size=(1, 16),
                padding='same',
                groups=self.F2,
                bias=False
            ),
            nn.Conv2d(
                self.F2,
                self.F2,
                kernel_size=(1, 1),
                bias=False
            )
        )

        self.bn_temp = nn.BatchNorm2d(self.F2)
        self.act_temp = nn.GELU()
        self.avgpool_temp = nn.AvgPool2d((1, poolSize2), (1, poolSize2))
        self.drop_temp = RDrop(dropout_rate)

        # =========================================================
        # 3. Real spatial Transformer branch
        #
        # Important:
        # This branch starts BEFORE conv_depth compresses electrode dimension.
        #
        # Shared feature:
        #   shared_x: (B, F1, C, T)
        #
        # Spatial tokens:
        #   mean over time -> (B, F1, C)
        #   permute        -> (B, C, F1)
        #
        # Transformer token number = C = 22 real electrodes.
        # =========================================================
        # 空间分支专用时间池化：把 T=1000 压缩成 K 个时间片
        # 这里 K=10，比直接 mean 更保留时间变化，又不会产生太多 token
        self.spatial_time_bins = 10
        self.spatial_time_pool = nn.AdaptiveAvgPool2d((eeg_chans, self.spatial_time_bins))
        self.spatial_pos_encoder = nn.Parameter(
            torch.randn(1, eeg_chans * self.spatial_time_bins, F1)
        )

        spatial_encoder_layer = nn.TransformerEncoderLayer(
            d_model=F1,
            nhead=heads_num,
            dim_feedforward=F1 * 4,
            dropout=dropout_rate,
            activation='gelu',
            batch_first=True
        )

        self.spatial_transformer = nn.TransformerEncoder(
            spatial_encoder_layer,
            num_layers=2
        )

        # Project spatial Transformer output from F1 to F2
        self.spatial_proj = nn.Sequential(
            nn.Linear(F1, self.F2),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )

        # =========================================================
        # 4. CAGAP fusion
        #
        # local_x:
        #   (B, F2, 1, L)
        #
        # spatial_map:
        #   (B, F2, 1, L)
        #
        # fusion_feature:
        #   (B, 2F2, 1, L)
        # =========================================================
        self.cagap_block = CAGAP(
            in_channels=self.F2 * 2,
            reduction=16
        )

        # =========================================================
        # 5. Classifiers
        # =========================================================
        self.flatten = nn.Flatten()

        self.classifier_eeg = LinearWithConstraint(
            self.F2 * self.seq_len,
            n_classes,
            max_norm=0.5
        )

        self.classifier_fusion = LinearWithConstraint(
            self.F2 * 2,
            n_classes,
            max_norm=0.5
        )

        # =========================================================
        # 6. Dynamic constrained gate
        #
        # Keep stable:
        #   CNN branch remains dominant.
        #   Fusion branch is complementary.
        # =========================================================
        self.gate_network = nn.Sequential(
            nn.Linear(self.F2 * self.seq_len + self.F2 * 2, 32),
            nn.GELU(),
            nn.Linear(32, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, debug=False):
        """
        Input:
            x: (B, C, T) or (B, 1, C, T)

        Output:
            final_decision: (B, n_classes)
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")

        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        elif len(x.shape) != 4:
            raise ValueError(
                f"Input shape must be (B,C,T) or (B,1,C,T), got {x.shape}"
            )

        if debug:
            print("Input:", x.shape)

        # =========================================================
        # Shared multi-scale temporal front-end
        # =========================================================
        shared_x = self.temporal_conv(x)

        if debug:
            print("After shared temporal_conv:", shared_x.shape)
            # expected: (B, F1, C, T)

        # =========================================================
        # Branch A: CNN local rhythm branch
        # =========================================================
        local_x = self.conv_depth(shared_x)
        local_x = self.bn_depth(local_x)
        local_x = self.act_depth(local_x)
        local_x = self.avgpool_depth(local_x)
        local_x = self.drop_depth(local_x)

        if debug:
            print("After spatial conv:", local_x.shape)
            # expected: (B, F2, 1, T/poolSize1)

        local_x = self.incept_temp(local_x)
        local_x = self.bn_temp(local_x)
        local_x = self.act_temp(local_x)
        local_x = self.avgpool_temp(local_x)
        local_x = self.drop_temp(local_x)

        if debug:
            print("CNN local feature:", local_x.shape)
            # expected: (B, F2, 1, seq_len)

        eeg_flat = self.flatten(local_x)
        out_eeg = self.classifier_eeg(eeg_flat)

        if debug:
            print("EEG flat:", eeg_flat.shape)
            print("out_eeg:", out_eeg.shape)

        # =========================================================
        # Branch B: real electrode-level spatial Transformer
        #
        # shared_x: (B, F1, C, T)
        # temporal average:
        #   spatial_tokens: (B, C, F1)
        # =========================================================
        # shared_x: (B, F1, C, T)
        # 先把时间维度压缩为 K 个时间片，而不是直接平均成 1 个值
        spatial_tokens = self.spatial_time_pool(shared_x)
        # spatial_tokens: (B, F1, C, K)

        B, F1, C, K = spatial_tokens.shape

        # 变成 token 序列：
        # 每个 token 表示“某个电极在某个时间片上的多尺度时间特征”
        spatial_tokens = spatial_tokens.permute(0, 2, 3, 1).contiguous()
        # (B, C, K, F1)

        spatial_tokens = spatial_tokens.view(B, C * K, F1)
        # (B, C*K, F1)

        spatial_tokens = spatial_tokens + self.spatial_pos_encoder
        # (B, C*K, F1)

        if debug:
            print("Spatial tokens:", spatial_tokens.shape)
            # expected: (B, eeg_chans, F1)

        spatial_out = self.spatial_transformer(spatial_tokens)

        if debug:
            print("Spatial Transformer out:", spatial_out.shape)
            # expected: (B, eeg_chans, F1)

        # Global spatial relation vector
        spatial_vec = spatial_out.mean(dim=1)
        spatial_vec = self.spatial_proj(spatial_vec)

        if debug:
            print("Spatial vector:", spatial_vec.shape)
            # expected: (B, F2)

        # Expand spatial vector to match local temporal feature map
        spatial_map = spatial_vec.view(
            spatial_vec.size(0),
            self.F2,
            1,
            1
        )

        spatial_map = spatial_map.expand(
            -1,
            -1,
            1,
            self.seq_len
        )

        if debug:
            print("Spatial map:", spatial_map.shape)
            # expected: (B, F2, 1, seq_len)

        # =========================================================
        # Feature-level fusion
        # =========================================================
        fusion_feature = torch.cat(
            (local_x, spatial_map),
            dim=1
        )

        if debug:
            print("Fusion feature:", fusion_feature.shape)
            # expected: (B, 2F2, 1, seq_len)

        fusion_global_feature = self.cagap_block(fusion_feature)
        fusion_flat = self.flatten(fusion_global_feature)

        out_fusion = self.classifier_fusion(fusion_flat)

        if debug:
            print("Fusion global:", fusion_global_feature.shape)
            print("Fusion flat:", fusion_flat.shape)
            print("out_fusion:", out_fusion.shape)

        # =========================================================
        # Dynamic constrained fusion
        # =========================================================
        gate_input = torch.cat(
            (eeg_flat, fusion_flat),
            dim=1
        )

        gate_weights = self.gate_network(gate_input)

        gate_score = gate_weights[:, 1].unsqueeze(1)

        # Stable constrained fusion:
        # fusion branch contributes 5%~20%
        weight_fusion = 0.05 + 0.15 * gate_score
        weight_eeg = 1.0 - weight_fusion

        final_decision = weight_eeg * out_eeg + weight_fusion * out_fusion

        if debug:
            print("Gate weights:", gate_weights.shape)
            print("Final decision:", final_decision.shape)

        return final_decision

    def summary(self):
        print("DualBranchModel Summary")
        print("=" * 80)
        print(f"Input shape: (Batch, 1, {self.eeg_chans}, {self.samples})")
        print(f"Output shape: (Batch, {self.n_classes})")
        print(f"Sequence length after pooling: {self.seq_len}")
        print(f"Number of trainable parameters: {count_parameters(self):,}")
        print("=" * 80)
        print("Architecture:")
        print("1. Shared Multi-scale Temporal Convolution")
        print("2. CNN Local Rhythm Branch: Spatial Conv + Temporal Inception")
        print("3. Spatial Transformer Branch: 22 Real Electrode Tokens")
        print("4. CAGAP Feature-level Fusion")
        print("5. Constrained Dynamic Decision Fusion")
        print("=" * 80)