# -*- coding: utf-8 -*-
"""
Definisi 4 Tahap Aditif Validasi 2 (Cabang B — Poin 1b):
  1. Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics
  2. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN
  3. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU
  4. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet)

Seluruh model mengimplementasikan antarmuka identik (B, T=20, F=10) -> (logits [B, 3], attn_weights [B, T])
sehingga dapat langsung ditukar ke `FalseTurnSignalEngine.seq_net` tanpa mengubah `main_track_c_bev_ipm.py`.
"""
import os
import sys

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import torch
import torch.nn as nn

from main_track_c_bev_ipm import DilatedTCNBlock, FEAT_DIM, SEQ_LEN

CLASS_NAMES_3 = ["LURUS (DI LAJUR)", "<< BELOK KIRI", "BELOK KANAN >>"]

CABANG_B_STAGES = [
    {
        "id": 1,
        "key": "01_baseline_ipm",
        "short_name": "1. Baseline (IPM Kinematics)",
        "full_name": "Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics",
        "added_module": "Baseline (Aturan Kinematika IPM)",
        "kind": "rule",
        "use_tcn": False,
        "use_bigru": False,
        "use_attn": False,
    },
    {
        "id": 2,
        "key": "02_tcn",
        "short_name": "2. + 1D-TCN",
        "full_name": "YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN",
        "added_module": "+ 1D-TCN",
        "kind": "neural",
        "use_tcn": True,
        "use_bigru": False,
        "use_attn": False,
    },
    {
        "id": 3,
        "key": "03_tcn_bigru",
        "short_name": "3. + 1D-TCN + BiGRU",
        "full_name": "YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU",
        "added_module": "+ BiGRU",
        "kind": "neural",
        "use_tcn": True,
        "use_bigru": True,
        "use_attn": False,
    },
    {
        "id": 4,
        "key": "04_full_spatiotemporal",
        "short_name": "4. + Self-Attention (Full)",
        "full_name": (
            "YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention "
            "(Full SpatioTemporalManeuverNet)"
        ),
        "added_module": "+ Self-Attention (Full)",
        "kind": "neural",
        "use_tcn": True,
        "use_bigru": True,
        "use_attn": True,
    },
]


class TemporalAblationNet(nn.Module):
    """
    Arsitektur modular aditif untuk Tahap 2, 3, dan 4 Validasi Cabang B.
    Pada Tahap 4 (use_tcn=True, use_bigru=True, use_attn=True), arsitekturnya identik
    dengan `SpatioTemporalManeuverNet` (~53.427 parameter).
    """

    def __init__(
        self,
        in_features: int = FEAT_DIM,
        hidden_dim: int = 48,
        num_classes: int = 3,
        use_tcn: bool = True,
        use_bigru: bool = True,
        use_attn: bool = True,
    ):
        super().__init__()
        self.use_tcn = bool(use_tcn)
        self.use_bigru = bool(use_bigru)
        self.use_attn = bool(use_attn)
        self.hidden_dim = int(hidden_dim)

        if self.use_tcn:
            self.stem = nn.Sequential(
                nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.GELU(),
            )
            self.tcn = DilatedTCNBlock(hidden_dim, dilation=2, dropout=0.10)
        else:
            self.stem = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.tcn = None

        if self.use_bigru:
            self.bigru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            out_dim = hidden_dim * 2
        else:
            self.bigru = None
            out_dim = hidden_dim

        if self.use_attn:
            self.attn_proj = nn.Linear(out_dim, hidden_dim)
            self.attn_score = nn.Linear(hidden_dim, 1, bias=False)
        else:
            self.attn_proj = None
            self.attn_score = None

        self.head = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor):
        if self.use_tcn:
            feat = self.tcn(self.stem(x.transpose(1, 2)))
            seq = feat.transpose(1, 2)
        else:
            seq = self.stem(x)

        if self.use_bigru:
            seq_out, _ = self.bigru(seq)
        else:
            seq_out = seq

        if self.use_attn:
            scores = self.attn_score(torch.tanh(self.attn_proj(seq_out))).squeeze(-1)
            attn_weights = torch.softmax(scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), seq_out).squeeze(1)
        else:
            bsz, tlen, _ = seq_out.shape
            attn_weights = torch.full(
                (bsz, tlen),
                1.0 / max(1, tlen),
                dtype=seq_out.dtype,
                device=seq_out.device,
            )
            context = seq_out.mean(dim=1)

        logits = self.head(context)
        return logits, attn_weights


class KinematicRuleBaselineNet(nn.Module):
    """
    Tahap 1 Baseline: Aturan ambang kinematika IPM sesaat (memoryless, 0 parameter terlatih).
    Hanya menggunakan kecepatan lateral ego-kompensasi pada frame terakhir t
    (ch 0 dikurangi ch 2), TANPA integrasi/memori 20-frame (ch 3).
    """

    def __init__(self, threshold: float = 0.28):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor):
        score = x[:, -1, 0] - x[:, -1, 2]

        bsz, tlen, _ = x.shape
        logits = torch.zeros((bsz, 3), dtype=x.dtype, device=x.device)
        logits[:, 0] = (self.threshold - score.abs()) * 4.5
        logits[:, 1] = (-score - self.threshold) * 4.5
        logits[:, 2] = (score - self.threshold) * 4.5

        attn_weights = torch.full(
            (bsz, tlen),
            1.0 / max(1, tlen),
            dtype=x.dtype,
            device=x.device,
        )
        return logits, attn_weights


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_stage_model(stage: dict, hidden_dim: int = 48) -> nn.Module:
    if stage["kind"] == "rule":
        return KinematicRuleBaselineNet()
    return TemporalAblationNet(
        in_features=FEAT_DIM,
        hidden_dim=hidden_dim,
        num_classes=3,
        use_tcn=stage["use_tcn"],
        use_bigru=stage["use_bigru"],
        use_attn=stage["use_attn"],
    )


def load_stage_model(stage: dict, weights_dir: str, device: str = "cuda:0"):
    """Memuat model Tahap 1-4 dalam mode eval FP32 + 1x warmup."""
    if stage["kind"] == "rule":
        net = KinematicRuleBaselineNet().to(device)
        net.eval()
        return net

    ckpt_path = os.path.join(weights_dir, f"{stage['key']}.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Bobot '{ckpt_path}' belum ditemukan. Jalankan terlebih dahulu:\n"
            f"  python ablation_temporal\\validasi_cabangB\\train_cabangB_models.py"
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = TemporalAblationNet(
        in_features=ckpt.get("feat_dim", FEAT_DIM),
        hidden_dim=ckpt.get("hidden_dim", 48),
        num_classes=3,
        use_tcn=stage["use_tcn"],
        use_bigru=stage["use_bigru"],
        use_attn=stage["use_attn"],
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with torch.no_grad():
        net(torch.zeros((2, SEQ_LEN, FEAT_DIM), dtype=torch.float32, device=device))
    return net
