"""Compact KWS baseline architectures sharing LogMelFrontend for apples-to-apples comparison."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontend import LogMelFrontend


class _DSConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel: tuple[int, int] = (3, 3), stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel, stride=stride, padding=pad, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DSCNN(nn.Module):
    """Depthwise-Separable CNN (Zhang et al., 2018) adapted to 64-mel BAAD clips."""

    def __init__(self, n_classes: int, n_mels: int = 64, channels: int = 128) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(n_mels=n_mels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DSConv2d(channels, channels),
            _DSConv2d(channels, channels, stride=(2, 2)),
            _DSConv2d(channels, channels),
            _DSConv2d(channels, channels, stride=(2, 2)),
            _DSConv2d(channels, channels),
        )
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav).unsqueeze(1)  # (B, 1, 64, T)
        h = self.blocks(self.stem(mel))
        emb = h.mean(dim=(-2, -1))
        return self.fc(emb), emb


class _TCSepBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel: int = 11, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = dilation * (kernel // 2)
        self.conv = nn.Sequential(
            nn.Conv1d(in_c, in_c, kernel, padding=pad, dilation=dilation, groups=in_c, bias=False),
            nn.Conv1d(in_c, out_c, 1, bias=False),
            nn.BatchNorm1d(out_c),
        )
        self.skip = nn.Identity() if in_c == out_c else nn.Sequential(
            nn.Conv1d(in_c, out_c, 1, bias=False),
            nn.BatchNorm1d(out_c),
        )
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.conv(x) + self.skip(x)))


class MatchboxNet(nn.Module):
    """1D Time-Channel Separable MatchboxNet-style architecture (Majumdar & Ginsburg, 2020)."""

    def __init__(self, n_classes: int, n_mels: int = 64, channels: int = 128) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(n_mels=n_mels)
        self.prolog = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _TCSepBlock(channels, channels, kernel=11),
            _TCSepBlock(channels, channels, kernel=13),
            _TCSepBlock(channels, channels, kernel=15),
            _TCSepBlock(channels, channels, kernel=17),
        )
        self.epilog = nn.Sequential(
            nn.Conv1d(channels, channels * 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels * 2),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(channels * 2, n_classes)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav)  # (B, 64, T)
        h = self.epilog(self.blocks(self.prolog(mel)))
        emb = h.mean(dim=-1)
        return self.fc(emb), emb


class _BCBlock(nn.Module):
    """Broadcasted Residual block (Kim et al., 2021)."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (1, 1), dilation: int = 1) -> None:
        super().__init__()
        self.f2 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=(3, 1), stride=stride, padding=(1, 0), groups=in_c if in_c == out_c else 1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.f1 = nn.Sequential(
            nn.Conv1d(out_c, out_c, kernel_size=3, padding=dilation, dilation=dilation, groups=out_c, bias=False),
            nn.BatchNorm1d(out_c),
            nn.SiLU(),
            nn.Conv1d(out_c, out_c, kernel_size=1, bias=False),
        )
        self.skip = None
        if in_c == out_c and stride == (1, 1):
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.f2(x)
        # Frequency average -> 1D temporal conv -> broadcast back to 2D
        t_feat = y.mean(dim=2)  # (B, C, T)
        t_out = self.f1(t_feat).unsqueeze(2)  # (B, C, 1, T)
        out = y + t_out
        if self.skip is not None:
            out = out + self.skip(x)
        return F.silu(out)


class BCResNet(nn.Module):
    """Broadcasted Residual Network (BC-ResNet-4 scale) for efficient KWS."""

    def __init__(self, n_classes: int, n_mels: int = 64, base_c: int = 32) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(n_mels=n_mels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, base_c * 2, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False),
            nn.BatchNorm2d(base_c * 2),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(
            _BCBlock(base_c * 2, base_c * 2, dilation=1),
            _BCBlock(base_c * 2, base_c * 2, dilation=2),
        )
        self.stage2 = nn.Sequential(
            _BCBlock(base_c * 2, base_c * 3, stride=(2, 2), dilation=1),
            _BCBlock(base_c * 3, base_c * 3, dilation=2),
        )
        self.stage3 = nn.Sequential(
            _BCBlock(base_c * 3, base_c * 4, stride=(2, 2), dilation=1),
            _BCBlock(base_c * 4, base_c * 4, dilation=4),
        )
        self.head = nn.Conv2d(base_c * 4, base_c * 6, kernel_size=1, bias=False)
        self.fc = nn.Linear(base_c * 6, n_classes)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav).unsqueeze(1)
        h = self.stage3(self.stage2(self.stage1(self.stem(mel))))
        h = self.head(h)
        emb = h.mean(dim=(-2, -1))
        return self.fc(emb), emb


class _ResBasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.down = nn.Identity() if (stride == 1 and in_c == out_c) else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out)) + self.down(x)
        return F.relu(out, inplace=True)


class AudioResNet18(nn.Module):
    """Standard 2D ResNet-18 audio spectrogram baseline."""

    def __init__(self, n_classes: int, n_mels: int = 64) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(n_mels=n_mels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.l1 = nn.Sequential(_ResBasicBlock(32, 32, 1), _ResBasicBlock(32, 32, 1))
        self.l2 = nn.Sequential(_ResBasicBlock(32, 64, 2), _ResBasicBlock(64, 64, 1))
        self.l3 = nn.Sequential(_ResBasicBlock(64, 128, 2), _ResBasicBlock(128, 128, 1))
        self.l4 = nn.Sequential(_ResBasicBlock(128, 256, 2), _ResBasicBlock(256, 256, 1))
        self.fc = nn.Linear(256, n_classes)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav).unsqueeze(1)
        h = self.l4(self.l3(self.l2(self.l1(self.stem(mel)))))
        emb = h.mean(dim=(-2, -1))
        return self.fc(emb), emb


def build_baseline(name: str, n_classes: int) -> nn.Module:
    name = name.lower()
    if name == "dscnn":
        return DSCNN(n_classes=n_classes)
    if name == "matchboxnet":
        return MatchboxNet(n_classes=n_classes)
    if name == "bcresnet":
        return BCResNet(n_classes=n_classes)
    if name == "resnet18":
        return AudioResNet18(n_classes=n_classes)
    raise ValueError(f"Unknown neural baseline: {name}")
