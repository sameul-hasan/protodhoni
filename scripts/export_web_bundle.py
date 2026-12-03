"""Export the Hardened ProtoDhoni model + EVT calibrator metadata for browser ONNX inference.

Usage:
    python scripts/export_web_bundle.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, WIN, WIN_S  # noqa: E402
from protodhoni.export_onnx import export_and_profile  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ProtoDhoni ONNX & browser calibrator metadata.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "work" / "ablations_t2_f0" / "hardened_fleurs_snr" / "checkpoint.pt",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "web" / "public" / "models")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / "protodhoni.onnx"
    meta_path = args.out_dir / "protodhoni_meta.json"

    profile = export_and_profile(args.checkpoint, onnx_path)
    model, _ = load_checkpoint(args.checkpoint, device=torch.device("cpu"))

    meta = {
        "model_name": "ProtoDhoni Hardened (Track 2 Fold 0)",
        "architecture": "Parametric Gabor Filterbank + Multi-Scale Dilated Encoder + Dual Hyperspherical Prototypes (MIL Top-K)",
        "sample_rate": SR,
        "win_samples": WIN,
        "win_sec": WIN_S,
        "word_names": model.word_names,
        "root_names": model.root_names,
        "word_to_roots": model.word_to_roots,
        "calibrator": model.calibrator.to_dict(),
        "profile": profile,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"onnx": str(onnx_path), "meta": str(meta_path), "profile": profile}, indent=2))


if __name__ == "__main__":
    main()
