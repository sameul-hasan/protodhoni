"""Evaluate ProtoDhoni Open-Bangla False-Alarm-Per-Hour (FAPH) on public google/fleurs bn_in test audio.

Usage:
    python scripts/eval_external_faph.py --checkpoint work/cv_t2/fold_0/checkpoint.pt
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, pick_device, to_float_mono  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402
from protodhoni.streaming import stream_detect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ProtoDhoni on FLEURS bn_in clean speech.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "work" / "cv_t2" / "fold_0" / "checkpoint.pt")
    parser.add_argument("--max-clips", type=int, default=150)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=150)
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "analysis" / "external_faph_report.json")
    args = parser.parse_args()

    ext_dir = ROOT / "work" / "external_fleurs_bn"
    ext_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    existing = sorted(ext_dir.glob("*.wav"))
    status = "ok"
    if len(existing) < args.max_clips:
        try:
            tar_path = hf_hub_download(
                repo_id="google/fleurs",
                filename="data/bn_in/audio/test.tar.gz",
                repo_type="dataset",
            )
            extracted = 0
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.lower().endswith(".wav"):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    sr, data = wavfile.read(io.BytesIO(raw))
                    wav = to_float_mono(data)
                    if sr != SR and len(wav) > 0:
                        g = int(np.gcd(sr, SR))
                        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
                    pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
                    wavfile.write(ext_dir / f"fleurs_{extracted:04d}.wav", SR, pcm)
                    extracted += 1
                    if extracted >= args.max_clips:
                        break
            # Delete cached tar.gz immediately to preserve disk space
            Path(tar_path).unlink(missing_ok=True)
        except Exception as exc:
            status = f"unavailable ({type(exc).__name__}: {exc})"

    wav_files = sorted(ext_dir.glob("*.wav"))[args.start_idx : min(args.end_idx, args.max_clips)]
    if not wav_files:
        payload = {"status": status, "n_clips": 0}
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return

    device = pick_device()
    model, _ = load_checkpoint(args.checkpoint, device=device)

    total_sec = 0.0
    clip_false_alarms = 0
    stream_events = 0
    event_types = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0}

    for p in wav_files:
        _, data = wavfile.read(p)
        wav = to_float_mono(data)
        total_sec += len(wav) / SR
        res = model.predict_structured(wav, sr=SR, device=device)
        if res["decision"] != "NON_ABUSIVE":
            clip_false_alarms += 1
        evs = stream_detect(model, wav, hop_s=0.1, min_hits=3, device=device)
        stream_events += len(evs)
        for ev in evs:
            if ev["decision"] in event_types:
                event_types[ev["decision"]] += 1

    if device.type == "mps":
        torch.mps.empty_cache()

    total_hours = total_sec / 3600.0
    total_min = total_sec / 60.0
    payload = {
        "status": "ok",
        "dataset": "google/fleurs (bn_in test)",
        "n_clips": len(wav_files),
        "total_duration_sec": round(total_sec, 2),
        "total_duration_min": round(total_min, 2),
        "clip_level_false_alarms": clip_false_alarms,
        "clip_level_rejection_rate": round(1.0 - clip_false_alarms / len(wav_files), 4),
        "stream_false_alarm_events": stream_events,
        "stream_event_types": event_types,
        "open_bangla_fapm": round(stream_events / max(1e-6, total_min), 2),
        "open_bangla_faph": round(stream_events / max(1e-6, total_hours), 1),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
