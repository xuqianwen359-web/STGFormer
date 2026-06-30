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


class DualBranchModel(nn.Module):
    """
    Dual-Branch EEG Model with True Branch-Level Gate.

    Main idea:
        1. Shared multi-scale temporal front-end.
        2. CNN branch for local spatio-temporal rhythm extraction.
        3. Electrode-Time Transformer branch for global spatial-temporal dependency.
        4. CAGAP is applied inside the Transformer branch.
        5. Branch-level dynamic gate fuses CNN decision and Transformer decision.
    """

    def __init__(
            self,
            eeg_chans=22,
            samples=1000,
            kerSize=32,
            kerSize_Tem=4,
            F1=32,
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
        #
        # shared_x:
        #   (B, F1, C, T)
        #
        # local_x:
        #   (B, F2, 1, seq_len)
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
        # 3. Electrode-Time Transformer branch
        #
        # Important:
        # This branch starts from shared_x BEFORE conv_depth.
        # Therefore, the Transformer can still see 22 real electrodes.
        #
        # shared_x:
        #   (B, F1, C, T)
        #
        # temporal pooling:
        #   (B, F1, C, K)
        #
        # token sequence:
        #   (B, C*K, F1)
        #
        # Transformer output:
        #   (B, C*K, F1)
        #
        # restored token feature map:
        #   (B, F1, C, K)
        # =========================================================
        self.spatial_time_bins = 10
        # =========================================================
        # MI-prior refinement for Transformer branch
        # 1) channel-wise spectral/rhythm reweighting
        # 2) spatial-preserving local refinement
        # =========================================================
        self.trans_rhythm_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(F1, max(F1 // 4, 4), bias=False),
            nn.GELU(),
            nn.Linear(max(F1 // 4, 4), F1, bias=False),
            nn.Sigmoid()
        )

        self.trans_spatial_refine = nn.Sequential(
            nn.Conv2d(
                F1,
                F1,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=F1,
                bias=False
            ),
            nn.BatchNorm2d(F1),
            nn.GELU()
        )

        self.spatial_time_pool = nn.AdaptiveAvgPool2d(
            (eeg_chans, self.spatial_time_bins)
        )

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

        # =========================================================
        # 4. Transformer-side CAGAP
        #
        # CAGAP is no longer used after CNN+Transformer concatenation.
        # It is now used inside the Transformer branch to recalibrate
        # the electrode-time token feature map.
        #
        # Input:
        #   trans_map: (B, F1, C, K)
        #
        # Output:
        #   trans_global: (B, F1, 1, 1)
        # =========================================================
        self.trans_cagap = CAGAP(
            in_channels=F1,
            reduction=4
        )

        # Project Transformer feature from F1 to F2
        self.trans_proj = nn.Sequential(
            nn.Linear(F1*2, self.F2),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )

        # =========================================================
        # 5. Classifiers
        #
        # CNN classifier:
        #   eeg_flat: (B, F2 * seq_len)
        #
        # Transformer classifier:
        #   trans_feat: (B, F2)
        # =========================================================
        self.flatten = nn.Flatten()

        self.classifier_eeg = LinearWithConstraint(
            self.F2 * self.seq_len,
            n_classes,
            max_norm=0.5
        )

        self.classifier_trans = LinearWithConstraint(
            self.F2,
            n_classes,
            max_norm=0.5
        )

        # =========================================================
        # 6. True branch-level dynamic gate
        #
        # Gate input:
        #   CNN feature + Transformer feature
        #
        # Gate output:
        #   weight_eeg, weight_trans
        #
        # Final decision:
        #   weight_eeg * out_eeg + weight_trans * out_trans
        # =========================================================
        gate_in_dim = self.F2 * self.seq_len + self.F2 + 5

        self.gate_network = nn.Sequential(
            nn.Linear(gate_in_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1),
            nn.Sigmoid()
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
        self.last_out_eeg = out_eeg.detach()

        if debug:
            print("EEG flat:", eeg_flat.shape)
            print("out_eeg:", out_eeg.shape)

        # =========================================================
        # Branch B: Electrode-Time Transformer branch
        # =========================================================
        # =========================================================
        # MI-prior refinement before Transformer
        # shared_x: (B, F1, C, T)
        # =========================================================
        rhythm_weight = self.trans_rhythm_gate(shared_x)
        rhythm_weight = rhythm_weight.view(shared_x.size(0), shared_x.size(1), 1, 1)

        rhythm_scale = 1.0 + 0.05 * (rhythm_weight - 0.5)

        trans_input = shared_x * rhythm_scale
        trans_input = trans_input + 0.05 * self.trans_spatial_refine(trans_input)

        spatial_tokens = self.spatial_time_pool(trans_input)
        # spatial_tokens: (B, F1, C, K)

        B, F1, C, K = spatial_tokens.shape

        spatial_tokens = spatial_tokens.permute(0, 2, 3, 1).contiguous()
        # (B, C, K, F1)

        spatial_tokens = spatial_tokens.view(B, C * K, F1)
        # (B, C*K, F1)

        spatial_tokens = spatial_tokens + self.spatial_pos_encoder
        # (B, C*K, F1)

        if debug:
            print("Spatial tokens:", spatial_tokens.shape)
            # expected: (B, C*K, F1)

        spatial_out = self.spatial_transformer(spatial_tokens)
        # (B, C*K, F1)

        if debug:
            print("Spatial Transformer out:", spatial_out.shape)

        # =========================================================
        # Restore Transformer tokens to electrode-time feature map
        # instead of directly applying mean pooling.
        # =========================================================
        trans_map = spatial_out.view(B, C, K, F1)
        # (B, C, K, F1)

        trans_map = trans_map.permute(0, 3, 1, 2).contiguous()
        # (B, F1, C, K)

        if debug:
            print("Transformer token map:", trans_map.shape)
            # expected: (B, F1, C, K)

        # =========================================================
        # Transformer-side CAGAP
        # CAGAP recalibrates Transformer token feature channels.
        # =========================================================
        # Keep coarse temporal information instead of compressing everything to (B, F1, 1, 1)
        # trans_map: (B, F1, C, K)
        trans_pool = F.adaptive_avg_pool2d(trans_map, (1, 2))
        # trans_pool: (B, F1, 1, 2)

        if debug:
            print("Transformer pooled map:", trans_pool.shape)

        trans_flat = self.flatten(trans_pool)
        # trans_flat: (B, F1 * 2)

        trans_feat = self.trans_proj(trans_flat)
        # trans_feat: (B, F2)

        out_trans = self.classifier_trans(trans_feat)
        # 用于训练辅助损失，不 detach
        self.out_trans_for_loss = out_trans

        # 用于日志观察，可以 detach
        self.last_out_trans = out_trans.detach()

        if debug:
            print("Transformer flat:", trans_flat.shape)
            print("Transformer feat:", trans_feat.shape)
            print("out_trans:", out_trans.shape)

        # =========================================================
        # True branch-level dynamic gate
        # =========================================================
        prob_eeg = F.softmax(out_eeg.detach(), dim=1)
        prob_trans = F.softmax(out_trans.detach(), dim=1)

        conf_eeg = prob_eeg.max(dim=1, keepdim=True)[0]
        conf_trans = prob_trans.max(dim=1, keepdim=True)[0]

        entropy_eeg = -(prob_eeg * torch.log(prob_eeg + 1e-8)).sum(dim=1, keepdim=True)
        entropy_trans = -(prob_trans * torch.log(prob_trans + 1e-8)).sum(dim=1, keepdim=True)

        disagree = F.kl_div(
        torch.log(prob_trans + 1e-8),
        prob_eeg,
        reduction='none'
        ).sum(dim=1, keepdim=True)

        gate_input = torch.cat(
        (
            eeg_flat,
            trans_feat,
            conf_eeg,
            conf_trans,
            entropy_eeg,
            entropy_trans,
            disagree
        ),
        dim=1
        )

        gate_score = self.gate_network(gate_input)

        weight_trans = 0.15 * gate_score
        weight_eeg = 1.0 - weight_trans

        final_decision = weight_eeg * out_eeg + weight_trans * out_trans
        # =========================================================
        # Store gate weights for analysis
        # 注意：
        # 1. detach() 只用于记录，不影响反向传播
        # 2. final_decision 仍然参与正常训练
        # 3. 不改变模型返回值，避免影响原训练代码
        # =========================================================
        self.last_weight_eeg = weight_eeg.detach()
        self.last_weight_trans = weight_trans.detach()
        self.last_gate_weights = gate_score.detach()

        self.last_conf_eeg = conf_eeg.detach()
        self.last_conf_trans = conf_trans.detach()
        self.last_entropy_eeg = entropy_eeg.detach()
        self.last_entropy_trans = entropy_trans.detach()
        self.last_disagree = disagree.detach()

        if debug:
            print("Gate score:", gate_score.shape)
            print("Mean gate_score:", gate_score.mean().item())
            print("Mean weight_eeg:", weight_eeg.mean().item())
            print("Mean weight_trans:", weight_trans.mean().item())
            print("Mean conf_eeg:", conf_eeg.mean().item())
            print("Mean conf_trans:", conf_trans.mean().item())
            print("Mean disagree:", disagree.mean().item())
            print("Final decision:", final_decision.shape)
        return final_decision

    def summary(self):
        print("DualBranchModel TrueGate-CAGAPTrans Summary")
        print("=" * 80)
        print(f"Input shape: (Batch, 1, {self.eeg_chans}, {self.samples})")
        print(f"Output shape: (Batch, {self.n_classes})")
        print(f"Sequence length after pooling: {self.seq_len}")
        print(f"Spatial-time tokens: {self.eeg_chans} x {self.spatial_time_bins}")
        print(f"Number of trainable parameters: {count_parameters(self):,}")
        print("=" * 80)
        print("Architecture:")
        print("1. Shared Multi-scale Temporal Convolution")
        print("2. CNN Local Rhythm Branch: Spatial Conv + Temporal Inception")
        print("3. Electrode-Time Transformer Branch from shared_x")
        print("4. Transformer-side CAGAP Recalibration")
        print("5. True Branch-level Dynamic Decision Fusion")
        print("=" * 80)