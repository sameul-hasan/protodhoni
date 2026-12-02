"""Sliding-window streaming inference and bleeping for continuous audio."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .audio import SR, WIN, WIN_S
from .model import ProtoDhoni


@torch.no_grad()
def stream_detect(
    model: ProtoDhoni,
    wav: np.ndarray,
    hop_s: float = 0.1,
    min_hits: int = 3,
    max_gap_windows: int = 2,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Run sliding-window detection over arbitrary-length 16 kHz audio and merge contiguous hits."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    hop = max(1, int(hop_s * SR))
    x = wav.astype(np.float32, copy=False)
    if len(x) <= WIN:
        res = model.predict_structured(x, sr=SR, span_offset_sec=0.0, device=device)
        return [res] if res["decision"] != "NON_ABUSIVE" else []

    starts = np.arange(0, len(x) - WIN + 1, hop)
    frames = np.stack([x[s : s + WIN] for s in starts])
    rms_db = 20.0 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-9)
    active_mask = rms_db > max(float(rms_db.max()) - 45.0, -65.0)
    active_idx = np.where(active_mask)[0]

    window_decisions: list[tuple[int, dict[str, Any]]] = []
    for i in range(0, len(active_idx), batch_size):
        batch_ids = active_idx[i : i + batch_size]
        bx = torch.from_numpy(frames[batch_ids]).to(device)
        out = model.forward(bx)
        w_cos = out["word_cos"].detach().cpu().numpy()
        r_cos = out["root_cos"].detach().cpu().numpy()
        attns_w = out["attn"].detach().cpu().numpy()
        attns_r = out["attn_root"].detach().cpu().numpy()
        for j, win_idx in enumerate(batch_ids):
            offset_sec = float(starts[win_idx]) / SR
            dec = model.calibrator.decide(
                word_cos=w_cos[j],
                root_cos=r_cos[j],
                word_names=model.word_names,
                root_names=model.root_names,
                word_to_roots=model.word_to_roots,
                span_sec=None,
            )
            if dec["decision"] != "NON_ABUSIVE":
                attn_sel = attns_r[j] if dec["decision"] == "SUSPECTED_UNSEEN" else attns_w[j]
                dec["span_sec"] = model._span_from_attention(attn_sel, offset_sec=offset_sec, win_s=WIN_S)
                window_decisions.append((int(win_idx), dec))

    if not window_decisions:
        return []

    events: list[list[tuple[int, dict[str, Any]]]] = [[window_decisions[0]]]
    for item in window_decisions[1:]:
        prev_idx, prev_dec = events[-1][-1]
        cur_idx, cur_dec = item
        same_target = (
            cur_dec["decision"] == prev_dec["decision"]
            and cur_dec["word"] == prev_dec["word"]
            and cur_dec["matched_root"] == prev_dec["matched_root"]
        )
        if cur_idx - prev_idx <= max_gap_windows + 1 and same_target:
            events[-1].append(item)
        else:
            events.append([item])

    merged: list[dict[str, Any]] = []
    for grp in events:
        if len(grp) < min_hits:
            continue
        best = max((g[1] for g in grp), key=lambda d: (d["confidence"], d["margin_score"]))
        t_start = min(g[1]["span_sec"][0] for g in grp if g[1]["span_sec"] is not None)
        t_end = max(g[1]["span_sec"][1] for g in grp if g[1]["span_sec"] is not None)
        merged.append(
            {
                "decision": best["decision"],
                "word": best["word"],
                "matched_root": best["matched_root"],
                "confidence": round(float(np.mean([g[1]["confidence"] for g in grp])), 4),
                "margin_score": best["margin_score"],
                "span_sec": [round(float(t_start), 2), round(float(t_end), 2)],
            }
        )
    return merged


def bleep_audio(wav: np.ndarray, events: list[dict[str, Any]], sr: int = SR, tone_hz: float = 1000.0) -> np.ndarray:
    """Replace detected spans in `wav` with a smooth 1 kHz bleep tone."""
    out = wav.astype(np.float32, copy=True)
    for ev in events:
        if ev["decision"] == "NON_ABUSIVE" or not ev.get("span_sec"):
            continue
        s = max(0, int(ev["span_sec"][0] * sr))
        e = min(len(out), int(ev["span_sec"][1] * sr))
        if e <= s:
            continue
        t = np.arange(e - s, dtype=np.float32) / float(sr)
        beep = 0.25 * np.sin(2.0 * np.pi * tone_hz * t).astype(np.float32)
        fade = min(int(0.015 * sr), (e - s) // 4)
        if fade > 0:
            env = np.ones_like(beep)
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            beep *= env
        out[s:e] = beep
    return out
