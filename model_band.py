import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.util import LinearWithConstraint


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EEGNetStyleBackbone(nn.Module):
    """
    EEGNet-style CNN backbone.
    输入:  (B, 1, C, T)
    输出:  (B, F2, 1, L)
    """
    def __init__(self, eeg_chans=22, samples=1000,
                 kerSize=64, F1=16, D=2,
                 poolSize1=8, poolSize2=8,
                 dropout_rate=0.3):
        super().__init__()

        self.F2 = F1 * D

        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kerSize), padding='same', bias=False),
            nn.BatchNorm2d(F1),
            nn.GELU()
        )

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(F1, self.F2, kernel_size=(eeg_chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(self.F2),
            nn.GELU(),
            nn.AvgPool2d((1, poolSize1), (1, poolSize1)),
            nn.Dropout2d(dropout_rate)
        )

        self.separable_temporal_conv = nn.Sequential(
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 16), padding='same',
                      groups=self.F2, bias=False),
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(self.F2),
            nn.GELU(),
            nn.AvgPool2d((1, poolSize2), (1, poolSize2)),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.separable_temporal_conv(x)
        return x


class My_Band_Model(nn.Module):
    """
    Dual-view token Transformer model.

    输入:
        (B, C, T)
        (B, 1, C, T)
        (B, num_views, C, T)

    当前建议使用普通输入 (B, C, T)。
    模型会自动复制成两个 view，用共享 EEGNet-style backbone 提取双视角特征。
    """
    def __init__(self, eeg_chans=22, samples=1000,
                 kerSize=64, F1=16, D=2,
                 poolSize1=8, poolSize2=8,
                 num_views=2,
                 heads_num=2,
                 dropout_rate=0.3,
                 n_classes=4):
        super().__init__()

        self.eeg_chans = eeg_chans
        self.samples = samples
        self.num_views = num_views
        self.n_classes = n_classes
        self.F2 = F1 * D

        self.backbone = EEGNetStyleBackbone(
            eeg_chans=eeg_chans,
            samples=samples,
            kerSize=kerSize,
            F1=F1,
            D=D,
            poolSize1=poolSize1,
            poolSize2=poolSize2,
            dropout_rate=dropout_rate
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, eeg_chans, samples)
            dummy_out = self.backbone(dummy)
            self.seq_len = dummy_out.shape[-1]

        self.classifier_eeg = LinearWithConstraint(
            self.F2 * self.seq_len,
            n_classes,
            max_norm=0.5
        )

        self.view_pos_embedding = nn.Parameter(
            torch.randn(1, num_views, self.F2)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.F2,
            nhead=heads_num,
            dim_feedforward=self.F2 * 4,
            dropout=dropout_rate,
            activation='gelu',
            batch_first=True
        )

        self.view_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        self.classifier_view = LinearWithConstraint(
            self.F2,
            n_classes,
            max_norm=0.5
        )

        self.gate_network = nn.Sequential(
            nn.Linear(self.F2 * self.seq_len + self.F2, 32),
            nn.GELU(),
            nn.Linear(32, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, debug=False):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")

        if x.dim() == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)

            # view 1：原始视角
            x1 = x

            # view 2：扰动视角，只在训练阶段生效
            x2 = F.dropout(
                x,
                p=0.15,
                training=self.training
            )

            # 拼成双视角输入: (B, 2, C, T)
            x = torch.cat([x1, x2], dim=1)

        elif x.dim() == 4 and x.shape[1] == 1:
            # 如果输入已经是 (B,1,C,T)，也构造双视角
            x1 = x
            x2 = F.dropout(
                x,
                p=0.15,
                training=self.training
            )
            x = torch.cat([x1, x2], dim=1)

        # 输入已经是 (B, num_views, C, T)
        elif x.dim() == 4 and x.shape[1] == self.num_views:
            pass

        else:
            raise ValueError(
                f"Input shape should be (B,C,T), (B,1,C,T), or "
                f"(B,{self.num_views},C,T), but got {x.shape}"
            )

        B, N, C, T = x.shape

        if debug:
            print("Input view shape:", x.shape)

        # 合并 batch 和 view 维度，送入共享 backbone
        x = x.reshape(B * N, 1, C, T)

        feat = self.backbone(x)  # (B*N, F2, 1, L)

        if debug:
            print("Backbone output:", feat.shape)

        # 恢复 view 维度
        feat = feat.reshape(B, N, self.F2, 1, self.seq_len)

        # =========================
        # 1. CNN 主分支
        # =========================
        eeg_feat = feat.mean(dim=1)  # (B, F2, 1, L)
        eeg_flat = eeg_feat.flatten(start_dim=1)

        out_eeg = self.classifier_eeg(eeg_flat)

        if debug:
            print("EEG feature:", eeg_feat.shape)
            print("EEG flat:", eeg_flat.shape)
            print("out_eeg:", out_eeg.shape)

        # =========================
        # 2. Dual-view token Transformer 辅助分支
        # =========================
        # 每个 view 经过 GAP 得到一个 view token
        view_tokens = feat.mean(dim=[3, 4])  # (B, N, F2)

        view_tokens = view_tokens + self.view_pos_embedding

        view_out = self.view_transformer(view_tokens)  # (B, N, F2)

        view_global = view_out.mean(dim=1)  # (B, F2)

        out_view = self.classifier_view(view_global)

        if debug:
            print("View tokens:", view_tokens.shape)
            print("View global:", view_global.shape)
            print("out_view:", out_view.shape)

        # =========================
        # 3. 主辅协同约束动态门控
        # =========================
        gate_input = torch.cat((eeg_flat, view_global), dim=1)
        gate_weights = self.gate_network(gate_input)

        gate_score = gate_weights[:, 1].unsqueeze(1)

        # 约束辅助 view-transformer 分支权重在 0.05~0.20
        weight_view = 0.05 + 0.15 * gate_score
        weight_eeg = 1.0 - weight_view

        final_decision = weight_eeg * out_eeg + weight_view * out_view

        if debug:
            print("Gate weights:", gate_weights.shape)
            print("weight_eeg:", weight_eeg[0].detach().cpu().numpy())
            print("weight_view:", weight_view[0].detach().cpu().numpy())
            print("Final decision:", final_decision.shape)

        return final_decision

    def summary(self):
        print("Model Summary: My_Band_Model / Dual-View Token Transformer")
        print("=" * 80)
        print(f"Input normal shape: (B, {self.eeg_chans}, {self.samples})")
        print(f"Input view shape  : (B, {self.num_views}, {self.eeg_chans}, {self.samples})")
        print(f"Number of views   : {self.num_views}")
        print(f"Backbone F2       : {self.F2}")
        print(f"Sequence length   : {self.seq_len}")
        print(f"Output classes    : {self.n_classes}")
        print(f"Trainable params  : {count_parameters(self):,}")
        print("=" * 80)


My_Model = My_Band_Model