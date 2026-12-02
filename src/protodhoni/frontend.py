"""Learnable parametric Sinc/Gabor filterbank and Log-Mel ablation frontend."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import SR


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _inv_sigmoid(p: torch.Tensor) -> torch.Tensor:
    p = torch.clamp(p, 1e-4, 1.0 - 1e-4)
    return torch.log(p / (1.0 - p))


class ParametricGaborFilterbank(nn.Module):
    """Learnable cosine-modulated Gaussian (Gabor) bandpass filterbank on raw 16 kHz waveforms.

    Every filter is strictly parameterized by physical center frequency f_c (Hz) and
    Gaussian envelope width sigma (s), computed in float32 for MPS numerical stability.
    """

    def __init__(
        self,
        n_filters: int = 64,
        kernel_size: int = 401,
        stride: int = 160,
        sr: int = SR,
        f_min: float = 50.0,
        f_max: float = 7600.0,
        sigma_min_ms: float = 1.5,
        sigma_max_ms: float = 12.0,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.sr = sr
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.sigma_min = float(sigma_min_ms) / 1000.0
        self.sigma_max = float(sigma_max_ms) / 1000.0

        # Mel-spaced initialization
        mels = torch.linspace(
            float(_hz_to_mel(torch.tensor(self.f_min))),
            float(_hz_to_mel(torch.tensor(self.f_max))),
            n_filters,
            dtype=torch.float32,
        )
        fc_init = _mel_to_hz(mels)
        fc_norm = (fc_init - self.f_min) / (self.f_max - self.f_min)
        self.fc_raw = nn.Parameter(_inv_sigmoid(fc_norm))

        # Bandwidth initialization (wider temporal envelope at low freqs, narrower at high freqs)
        sigma_init = torch.linspace(0.009, 0.003, n_filters, dtype=torch.float32)
        sigma_norm = (sigma_init - self.sigma_min) / (self.sigma_max - self.sigma_min)
        self.sigma_raw = nn.Parameter(_inv_sigmoid(sigma_norm))

        half = kernel_size // 2
        t = (torch.arange(kernel_size, dtype=torch.float32) - half) / float(sr)
        self.register_buffer("t_grid", t.unsqueeze(0))  # (1, K)
        self.register_buffer("hann", torch.hann_window(kernel_size, dtype=torch.float32).unsqueeze(0))

    def physical_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        fc = self.f_min + (self.f_max - self.f_min) * torch.sigmoid(self.fc_raw.float())
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.sigma_raw.float())
        return fc, sigma

    def get_physical_params(self) -> dict[str, list[float]]:
        with torch.no_grad():
            fc, sigma = self.physical_params()
            return {
                "f_c_hz": fc.detach().cpu().tolist(),
                "sigma_ms": (sigma.detach().cpu() * 1000.0).tolist(),
            }

    def build_kernels(self) -> torch.Tensor:
        fc, sigma = self.physical_params()
        t = self.t_grid  # (1, K)
        carrier = torch.cos(2.0 * math.pi * fc.unsqueeze(1) * t)
        envelope = torch.exp(-0.5 * (t / (sigma.unsqueeze(1) + 1e-6)) ** 2)
        kernels = self.hann * carrier * envelope
        kernels = kernels / (kernels.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        return kernels.unsqueeze(1)  # (n_filters, 1, K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        kernels = self.build_kernels()
        filtered = F.conv1d(x.unsqueeze(1), kernels, stride=self.stride, padding=self.kernel_size // 2)
        power = torch.log(filtered.pow(2) + 1e-6)
        mean = power.mean(dim=-1, keepdim=True)
        std = power.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
        return (power - mean) / std


class LogMelFrontend(nn.Module):
    """Fixed triangular Log-Mel frontend for Gabor vs. Log-Mel ablation."""

    def __init__(
        self,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        sr: int = SR,
        f_min: float = 50.0,
        f_max: float = 7600.0,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32))
        fb = self._build_mel_fb(n_mels, n_fft, sr, f_min, f_max)
        self.register_buffer("mel_fb", fb)

    @staticmethod
    def _build_mel_fb(n_mels: int, n_fft: int, sr: int, f_min: float, f_max: float) -> torch.Tensor:
        n_freqs = n_fft // 2 + 1
        mel_pts = torch.linspace(
            float(_hz_to_mel(torch.tensor(f_min))),
            float(_hz_to_mel(torch.tensor(f_max))),
            n_mels + 2,
        )
        hz_pts = _mel_to_hz(mel_pts)
        bins = torch.floor((n_fft + 1) * hz_pts / sr).long()
        fb = torch.zeros(n_mels, n_freqs, dtype=torch.float32)
        for m in range(1, n_mels + 1):
            left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
            if center > left:
                for k in range(left, center):
                    if 0 <= k < n_freqs:
                        fb[m - 1, k] = (k - left) / float(center - left)
            if right > center:
                for k in range(center, right):
                    if 0 <= k < n_freqs:
                        fb[m - 1, k] = (right - k) / float(right - center)
            if 0 <= center < n_freqs and fb[m - 1].sum() == 0:
                fb[m - 1, center] = 1.0
        return fb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spec.real.pow(2) + spec.imag.pow(2)  # (B, n_freqs, T)
        mel = torch.matmul(self.mel_fb, power)
        log_mel = torch.log(mel + 1e-6)
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
        return (log_mel - mean) / std
