"""CLI inference for ProtoDhoni returning the single unified structured JSON output.

Usage:
    python scripts/infer.py --checkpoint work/t2_f0/checkpoint.pt --audio sample.wav
    python scripts/infer.py --checkpoint work/t2_f0/checkpoint.pt --audio long.wav --stream --bleep bleeped.wav
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, load_wav, pick_device  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402
from protodhoni.streaming import bleep_audio, stream_detect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProtoDhoni structured JSON inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--stream", action="store_true", help="Run sliding-window streaming detection over full audio")
    parser.add_argument("--hop-s", type=float, default=0.1)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--bleep", type=Path, default=None, help="Optional output WAV path with detected spans bleeped")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = pick_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    wav = load_wav(args.audio, target_sr=SR)

    if args.stream:
        events = stream_detect(model, wav, hop_s=args.hop_s, min_hits=args.min_hits, device=device)
        if args.bleep is not None:
            bleeped = bleep_audio(wav, events, sr=SR)
            pcm = np.clip(np.round(bleeped * 32767.0), -32768, 32767).astype(np.int16)
            args.bleep.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(args.bleep, SR, pcm)
        print(json.dumps(events, ensure_ascii=False, indent=2))
    else:
        result = model.predict_structured(wav, sr=SR, device=device)
        if args.bleep is not None and result["decision"] != "NON_ABUSIVE":
            bleeped = bleep_audio(wav, [result], sr=SR)
            pcm = np.clip(np.round(bleeped * 32767.0), -32768, 32767).astype(np.int16)
            args.bleep.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(args.bleep, SR, pcm)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
