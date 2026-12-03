"""Multi-scale dilated pattern encoder with Local Multi-Instance (MIL) sub-word & word hyperspherical embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class MultiScalePatternBlock(nn.Module):
    """Parallel dilated depthwise-separable convolutions capturing sub-word & word spans."""

    def __init__(
        self,
        channels: int,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding=d * (kernel_size // 2),
                    dilation=d,
                    groups=channels,
                    bias=False,
                )
                for d in dilations
            ]
        )
        self.fuse = nn.Conv1d(channels * len(dilations), channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()
        self.se = SEBlock1D(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi = torch.cat([b(x) for b in self.branches], dim=1)
        h = self.act(self.bn(self.fuse(multi)))
        h = self.drop(self.se(h))
        return x + h


class AttentiveSubWordPooling(nn.Module):
    """Temporal attention pooling returning both statistical embedding and frame weights."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(16, channels // 4)
        self.attn = nn.Sequential(
            nn.Conv1d(channels, mid, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(mid, 1, kernel_size=1),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.attn(h).squeeze(1)  # (B, T)
        alpha = torch.softmax(logits, dim=-1)  # (B, T)
        alpha_exp = alpha.unsqueeze(1)  # (B, 1, T)
        mu = (h * alpha_exp).sum(dim=-1)  # (B, C)
        var = ((h - mu.unsqueeze(-1)).pow(2) * alpha_exp).sum(dim=-1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        return torch.cat([mu, std], dim=-1), alpha


class MultiScalePatternEncoder(nn.Module):
    """Decoupled Dual Hierarchical Hypersphere Encoder with Local MIL Sub-Word Sequence:
    - Sub-word branch -> local frame sequence z_root_seq in (B, T_sub, d) on S_r^(d-1)
    - Full-word branch -> pooled utterance vector z_word in (B, d) on S_w^(d-1)
    """

    def __init__(
        self,
        in_channels: int = 64,
        hidden_dim: int = 192,
        embed_dim: int = 192,
        num_blocks: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if num_blocks < 2:
            raise ValueError("num_blocks must be >= 2 for hierarchical sub-word/word split")
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.sub_blocks = nn.ModuleList(
            [MultiScalePatternBlock(hidden_dim, dilations=(1, 2, 4), dropout=dropout)]
        )
        self.downsample = nn.AvgPool1d(kernel_size=2, stride=2)
        self.word_blocks = nn.ModuleList(
            [
                MultiScalePatternBlock(hidden_dim, dilations=(1, 2, 4), dropout=dropout)
                for _ in range(num_blocks - 1)
            ]
        )

        # Local frame-level projection for MIL sub-word root scanning
        self.proj_root = nn.Sequential(
            nn.Conv1d(hidden_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(embed_dim),
        )

        # Full-word branch
        self.pool_word = AttentiveSubWordPooling(hidden_dim)
        self.proj_word = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(feat.float())
        for blk in self.sub_blocks:
            h = blk(h)
        h_sub = self.downsample(h)  # (B, hidden_dim, T_sub)

        r_seq = self.proj_root(h_sub).transpose(1, 2)  # (B, T_sub, embed_dim)
        z_root_seq = F.normalize(r_seq, p=2, dim=-1)

        h_word = h_sub
        for blk in self.word_blocks:
            h_word = blk(h_word)

        pooled_word, attn_word = self.pool_word(h_word)
        z_word = F.normalize(self.proj_word(pooled_word), p=2, dim=-1)
        return z_word, z_root_seq, attn_word
