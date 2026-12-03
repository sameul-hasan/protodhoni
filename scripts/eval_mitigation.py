"""Evaluate Section VI-E Mitigation Study: Baseline vs. Open-Speech + Multi-SNR Hardened ProtoDhoni.

Evaluates cleanly with zero leakage:
  1. BAAD Track 2 Fold 0 Test Set (Baseline, Log-Mel, Hardened)
  2. Clean to 0 dB SNR Stress Test (updating work/analysis/snr_stress_report.json with gabor_hardened)
  3. Held-out 50 continuous FLEURS bn_in sentences (fleurs_0100.wav .. fleurs_0149.wav)

Usage:
    python scripts/eval_mitigation.py
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, WIN, fit_window, pick_device, to_float_mono  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402
from protodhoni.streaming import stream_detect  # noqa: E402
from scripts.analyze_journal import add_noise_at_snr, load_cache  # noqa: E402
from scripts.train_protodhoni import evaluate_tristate  # noqa: E402


@torch.no_grad()
def eval_baad_fold0(ckpt_path: Path, fold0_rows: list[dict], clean_clips: list[np.ndarray], device: torch.device) -> dict:
    model, _ = load_checkpoint(ckpt_path, device=device)
    xs = np.stack(clean_clips)
    w_cos_list, r_cos_list = [], []
    for i in range(0, len(xs), 128):
        out = model(torch.from_numpy(xs[i : i + 128]).to(device))
        w_cos_list.append(out["word_cos"].detach().cpu().numpy())
        r_cos_list.append(out["root_cos"].detach().cpu().numpy())
    w_cos = np.concatenate(w_cos_list, axis=0)
    r_cos = np.concatenate(r_cos_list, axis=0)
    m = evaluate_tristate(model, fold0_rows, w_cos, r_cos)
    if device.type == "mps":
        torch.mps.empty_cache()
    return m


@torch.no_grad()
def eval_snr_curve(ckpt_path: Path, fold0_rows: list[dict], clean_clips: list[np.ndarray], device: torch.device) -> list[dict]:
    model, _ = load_checkpoint(ckpt_path, device=device)
    snr_levels: list[float | None] = [None, 20.0, 10.0, 5.0, 0.0]
    curve = []
    for snr in snr_levels:
        rng = np.random.default_rng(1234)
        noisy_batch = np.stack([add_noise_at_snr(c, snr, rng, ext_noises=None) for c in clean_clips])
        w_cos_list, r_cos_list = [], []
        for i in range(0, len(noisy_batch), 128):
            out = model(torch.from_numpy(noisy_batch[i : i + 128]).to(device))
            w_cos_list.append(out["word_cos"].detach().cpu().numpy())
            r_cos_list.append(out["root_cos"].detach().cpu().numpy())
        w_cos = np.concatenate(w_cos_list, axis=0)
        r_cos = np.concatenate(r_cos_list, axis=0)

        seen_ok, seen_flag, close_rej, rel_flag = [], [], [], []
        for i, r in enumerate(fold0_rows):
            dec = model.calibrator.decide(w_cos[i], r_cos[i], model.word_names, model.root_names, model.word_to_roots)
            pred_w = model.word_names[int(np.argmax(w_cos[i]))]
            grp = r["unseen_group"]
            if grp == "seen":
                seen_ok.append(int(pred_w == r["label"]))
                seen_flag.append(int(dec["decision"] != "NON_ABUSIVE"))
            elif grp == "close_word":
                close_rej.append(int(dec["decision"] == "NON_ABUSIVE"))
            elif grp == "unseen_related":
                rel_flag.append(int(dec["decision"] != "NON_ABUSIVE"))
        curve.append(
            {
                "snr_db": "Clean" if snr is None else snr,
                "closed_seen_word_accuracy": round(float(np.mean(seen_ok)), 4),
                "tristate_seen_abusive_recall": round(float(np.mean(seen_flag)), 4),
                "close_word_rejection_rate": round(float(np.mean(close_rej)), 4),
                "unseen_related_flagged_recall": round(float(np.mean(rel_flag)), 4),
            }
        )
    if device.type == "mps":
        torch.mps.empty_cache()
    return curve


@torch.no_grad()
def eval_heldout_fleurs(ckpt_path: Path, wav_files: list[Path], device: torch.device) -> dict:
    model, _ = load_checkpoint(ckpt_path, device=device)
    total_sec = 0.0
    clip_fa = 0
    event_types = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0}
    for p in wav_files:
        _, data = wavfile.read(p)
        wav = to_float_mono(data)
        total_sec += len(wav) / SR
        res = model.predict_structured(wav, sr=SR, device=device)
        if res["decision"] != "NON_ABUSIVE":
            clip_fa += 1
        evs = stream_detect(model, wav, hop_s=0.1, min_hits=3, device=device)
        for ev in evs:
            if ev["decision"] in event_types:
                event_types[ev["decision"]] += 1
    if device.type == "mps":
        torch.mps.empty_cache()

    total_min = total_sec / 60.0
    total_hr = total_sec / 3600.0
    n_ab = event_types["ABUSIVE"]
    n_su = event_types["SUSPECTED_UNSEEN"]
    n_tot = n_ab + n_su
    return {
        "n_clips": len(wav_files),
        "files_range": f"{wav_files[0].name}..{wav_files[-1].name}",
        "total_duration_sec": round(total_sec, 2),
        "total_duration_min": round(total_min, 2),
        "clip_level_false_alarms": clip_fa,
        "clip_level_rejection_rate": round(1.0 - clip_fa / max(1, len(wav_files)), 4),
        "stream_event_types": event_types,
        "stream_total_false_alarms": n_tot,
        "abusive_fapm": round(n_ab / max(1e-6, total_min), 2),
        "abusive_faph": round(n_ab / max(1e-6, total_hr), 1),
        "suspected_fapm": round(n_su / max(1e-6, total_min), 2),
        "suspected_faph": round(n_su / max(1e-6, total_hr), 1),
        "total_fapm": round(n_tot / max(1e-6, total_min), 2),
        "total_faph": round(n_tot / max(1e-6, total_hr), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Mitigation Study (Open-Speech + Multi-SNR Hardening).")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--baseline-ckpt", type=Path, default=ROOT / "work" / "cv_t2" / "fold_0" / "checkpoint.pt")
    parser.add_argument("--logmel-ckpt", type=Path, default=ROOT / "work" / "ablations_t2_f0" / "logmel" / "checkpoint.pt")
    parser.add_argument(
        "--hardened-ckpt",
        type=Path,
        default=ROOT / "work" / "ablations_t2_f0" / "hardened_fleurs_snr" / "checkpoint.pt",
    )
    parser.add_argument("--fleurs-start-idx", type=int, default=100)
    parser.add_argument("--fleurs-end-idx", type=int, default=150)
    args = parser.parse_args()

    device = pick_device()
    rows, clips = load_cache(args.work_dir)
    fold0_rows = [r for r in rows if int(r["fold"]) == 0]
    clean_clips = [fit_window(clips[int(r["idx"])], WIN, rng=None) for r in fold0_rows]

    fleurs_dir = args.work_dir / "external_fleurs_bn"
    heldout_fleurs = sorted(fleurs_dir.glob("*.wav"))[args.fleurs_start_idx : args.fleurs_end_idx]
    assert len(heldout_fleurs) > 0, f"No held-out FLEURS wavs found in {fleurs_dir}"

    analysis_dir = args.work_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    baad_fold0 = {
        "baseline_gabor": eval_baad_fold0(args.baseline_ckpt, fold0_rows, clean_clips, device),
        "logmel_ablation": eval_baad_fold0(args.logmel_ckpt, fold0_rows, clean_clips, device),
        "hardened_gabor": eval_baad_fold0(args.hardened_ckpt, fold0_rows, clean_clips, device),
    }

    snr_path = analysis_dir / "snr_stress_report.json"
    snr_data = json.loads(snr_path.read_text()) if snr_path.exists() else {}
    if "gabor_full_mil" not in snr_data:
        snr_data["gabor_full_mil"] = eval_snr_curve(args.baseline_ckpt, fold0_rows, clean_clips, device)
    if "logmel_ablation" not in snr_data:
        snr_data["logmel_ablation"] = eval_snr_curve(args.logmel_ckpt, fold0_rows, clean_clips, device)
    snr_data["gabor_hardened"] = eval_snr_curve(args.hardened_ckpt, fold0_rows, clean_clips, device)
    snr_path.write_text(json.dumps(snr_data, indent=2) + "\n", encoding="utf-8")

    fleurs_heldout = {
        "baseline_gabor": eval_heldout_fleurs(args.baseline_ckpt, heldout_fleurs, device),
        "hardened_gabor": eval_heldout_fleurs(args.hardened_ckpt, heldout_fleurs, device),
    }

    report = {
        "device": str(device),
        "baad_fold0": baad_fold0,
        "snr_curves": snr_data,
        "heldout_fleurs_50": fleurs_heldout,
    }
    (analysis_dir / "mitigation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_text = json.dumps(
        {
            "baad_fold0_summary": {
                k: {
                    "seen_acc": v["closed_seen_word_accuracy"],
                    "macro_f1": v["closed_seen_macro_f1"],
                    "close_reject": v["close_word_rejection_rate"],
                    "auroc": v["binary_auroc_combined"],
                    "unseen_related": v.get("unseen_related_flagged_recall"),
                    "unseen_suspected": v.get("unseen_related_suspected_rate"),
                }
                for k, v in baad_fold0.items()
            },
            "snr_curves": snr_data,
            "heldout_fleurs_50": fleurs_heldout,
        },
        ensure_ascii=False,
        indent=2,
    )
    (log_dir / "mitigation_eval.log").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
