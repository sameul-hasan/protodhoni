"""Unified ProtoDhoni model, structured JSON inference, and checkpoint serialization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample_poly

from .audio import SR, WIN, WIN_S, fit_window
from .encoder import MultiScalePatternEncoder
from .frontend import LogMelFrontend, ParametricGaborFilterbank
from .prototypes import DualHypersphericalHead, EVTTriStateCalibrator


class ProtoDhoni(nn.Module):
    """From-scratch Parametric Phonetic Pattern Finder with Decoupled Dual Hyperspherical Prototypes."""

    def __init__(
        self,
        word_names: list[str],
        root_names: list[str],
        word_to_roots: dict[str, list[str]] | None = None,
        frontend_type: str = "gabor",
        n_filters: int = 64,
        hidden_dim: int = 192,
        embed_dim: int = 192,
        num_blocks: int = 4,
        dropout: float = 0.15,
        use_evt: bool = True,
        use_roots: bool = True,
    ) -> None:
        super().__init__()
        self.word_names = list(word_names)
        self.root_names = list(root_names)
        self.word_to_roots = dict(word_to_roots or {})
        self.frontend_type = frontend_type
        self.config = {
            "frontend_type": frontend_type,
            "n_filters": n_filters,
            "hidden_dim": hidden_dim,
            "embed_dim": embed_dim,
            "num_blocks": num_blocks,
            "dropout": dropout,
            "use_evt": use_evt,
            "use_roots": use_roots,
        }

        if frontend_type == "gabor":
            self.frontend: nn.Module = ParametricGaborFilterbank(n_filters=n_filters)
        elif frontend_type == "logmel":
            self.frontend = LogMelFrontend(n_mels=n_filters)
        else:
            raise ValueError(f"Unknown frontend_type: {frontend_type}")

        self.encoder = MultiScalePatternEncoder(
            in_channels=n_filters,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            dropout=dropout,
        )
        self.head = DualHypersphericalHead(
            n_words=len(self.word_names),
            n_roots=len(self.root_names),
            embed_dim=embed_dim,
        )
        self.calibrator = EVTTriStateCalibrator(use_evt=use_evt, use_roots=use_roots)

    def forward(self, waveforms: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.frontend(waveforms.float())
        z_word, z_root_seq, attn_word = self.encoder(feat)
        word_cos, root_cos, root_cos_seq, attn_root = self.head(z_word, z_root_seq)
        return {
            "z_word": z_word,
            "z_root_seq": z_root_seq,
            "attn": attn_word,
            "attn_root": attn_root,
            "word_cos": word_cos,
            "root_cos": root_cos,
            "root_cos_seq": root_cos_seq,
        }

    @staticmethod
    def _span_from_attention(attn: np.ndarray, offset_sec: float = 0.0, win_s: float = WIN_S) -> list[float]:
        if len(attn) == 0:
            return [round(offset_sec, 2), round(offset_sec + win_s, 2)]
        thresh = max(float(attn.max()) * 0.35, float(attn.mean()))
        active = np.where(attn >= thresh)[0]
        if len(active) == 0:
            peak = int(np.argmax(attn))
            s_frac = max(0.0, (peak - 2) / len(attn))
            e_frac = min(1.0, (peak + 3) / len(attn))
        else:
            s_frac = max(0.0, int(active[0]) / len(attn))
            e_frac = min(1.0, (int(active[-1]) + 1) / len(attn))
        start = offset_sec + s_frac * win_s
        end = max(start + 0.15, offset_sec + e_frac * win_s)
        return [round(float(start), 2), round(float(end), 2)]

    @torch.no_grad()
    def predict_structured(
        self,
        wav: np.ndarray,
        sr: int = SR,
        span_offset_sec: float = 0.0,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        self.eval()
        if sr != SR and len(wav) > 0:
            g = int(np.gcd(sr, SR))
            wav = resample_poly(wav.astype(np.float32), SR // g, sr // g).astype(np.float32)
        clip = fit_window(wav.astype(np.float32), WIN, rng=None)
        if device is None:
            device = next(self.parameters()).device
        x = torch.from_numpy(clip).unsqueeze(0).to(device)
        out = self.forward(x)
        word_cos = out["word_cos"][0].detach().cpu().numpy()
        root_cos = out["root_cos"][0].detach().cpu().numpy()
        attn_word = out["attn"][0].detach().cpu().numpy()
        attn_root = out["attn_root"][0].detach().cpu().numpy()

        dec = self.calibrator.decide(
            word_cos=word_cos,
            root_cos=root_cos,
            word_names=self.word_names,
            root_names=self.root_names,
            word_to_roots=self.word_to_roots,
            span_sec=None,
        )
        if dec["decision"] == "ABUSIVE":
            dec["span_sec"] = self._span_from_attention(attn_word, offset_sec=span_offset_sec, win_s=WIN_S)
        elif dec["decision"] == "SUSPECTED_UNSEEN":
            dec["span_sec"] = self._span_from_attention(attn_root, offset_sec=span_offset_sec, win_s=WIN_S)
        return dec


def save_checkpoint(model: ProtoDhoni, path: str | Path, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "config": model.config,
        "word_names": model.word_names,
        "root_names": model.root_names,
        "word_to_roots": model.word_to_roots,
        "calibrator": model.calibrator.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[ProtoDhoni, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = ProtoDhoni(
        word_names=payload["word_names"],
        root_names=payload["root_names"],
        word_to_roots=payload.get("word_to_roots", {}),
        frontend_type=cfg["frontend_type"],
        n_filters=cfg["n_filters"],
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        num_blocks=cfg["num_blocks"],
        dropout=cfg.get("dropout", 0.15),
        use_evt=cfg.get("use_evt", True),
        use_roots=cfg.get("use_roots", True),
    )
    model.load_state_dict(payload["state_dict"])
    model.calibrator = EVTTriStateCalibrator.from_dict(payload["calibrator"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, payload.get("extra", {})
