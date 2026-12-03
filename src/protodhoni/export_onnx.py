"""Export ProtoDhoni to ONNX, verify numerical parity against PyTorch, and profile latency & size.

Usage:
    python src/protodhoni/export_onnx.py --checkpoint work/ablations_t2_f0/full_mil/checkpoint.pt --out work/ablations_t2_f0/full_mil/protodhoni.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import WIN  # noqa: E402
from protodhoni.model import ProtoDhoni, load_checkpoint  # noqa: E402


class _ProtoDhoniONNXWrapper(nn.Module):
    def __init__(self, model: ProtoDhoni) -> None:
        super().__init__()
        self.model = model

    def forward(self, waveforms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(waveforms)
        return out["word_cos"], out["root_cos"], out["attn"], out["attn_root"]


def export_and_profile(
    checkpoint_path: str | Path,
    onnx_out_path: str | Path,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> dict[str, float]:
    model, _ = load_checkpoint(checkpoint_path, device=torch.device("cpu"))
    model.eval()
    wrapper = _ProtoDhoniONNXWrapper(model).eval()

    dummy = torch.randn(1, WIN, dtype=torch.float32)
    out_path = Path(onnx_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["waveforms"],
        output_names=["word_cos", "root_cos", "attn", "attn_root"],
        dynamic_axes={"waveforms": {0: "batch"}, "word_cos": {0: "batch"}, "root_cos": {0: "batch"}, "attn": {0: "batch"}, "attn_root": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy)]

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"waveforms": dummy.numpy()})
    max_abs_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))

    # Latency benchmark on CPUExecutionProvider
    x_np = dummy.numpy()
    for _ in range(n_warmup):
        sess.run(None, {"waveforms": x_np})
    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {"waveforms": x_np})
    elapsed = time.perf_counter() - t0
    latency_ms = (elapsed / n_runs) * 1000.0
    rtf = latency_ms / 1500.0
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    return {
        "onnx_size_mb": round(size_mb, 3),
        "max_abs_diff": float(max_abs_diff),
        "cpu_latency_ms_per_clip": round(latency_ms, 3),
        "rtf": round(rtf, 5),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ProtoDhoni to ONNX and profile CPU latency.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    profile = export_and_profile(args.checkpoint, args.out)
    profile_path = args.out.with_suffix(".profile.json")
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
