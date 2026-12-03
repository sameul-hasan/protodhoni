"""Comprehensive Q2 journal analysis suite for ProtoDhoni:
1. 5-fold out-of-fold Dialect & Gender Fairness audit
2. Noise & SNR Stress Test (Clean, 20, 10, 5, 0 dB) comparing Gabor vs. Log-Mel
3. Continuous Streaming Evaluation on BAAD Raw Data/ + Close-Word FAPM/FAPH
4. Gabor filterbank parameter & hypersphere embedding interpretability dump

Usage:
    python scripts/analyze_journal.py
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, lfilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, WIN, fit_window, load_wav, pick_device  # noqa: E402
from protodhoni.frontend import ParametricGaborFilterbank  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402
from protodhoni.streaming import stream_detect  # noqa: E402

DATA_DIR = ROOT / "BAAD A Multipurpose Dataset for Automatic Bangla Offensive Speech Recognition"
RAW_DIR = DATA_DIR / "Raw Data"


def normalize_district(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name).strip())
    mapping = {
        "Dahaka": "Dhaka",
        "Mymenshing": "Mymensingh",
        "Narayangang": "Narayanganj",
        "Chittagong": "Chattogram",
        "Chattagram": "Chattogram",
        "Vola": "Bhola",
        "Nogaon": "Naogaon",
        "Cumilla": "Cumilla",
        "Comilla": "Cumilla",
        "Jhenida": "Jhenaidah",
        "Gopalgonj": "Gopalganj",
        "Munshigonj": "Munshiganj",
    }
    return mapping.get(s, s or "Unknown")


def load_cache(work_dir: Path) -> tuple[list[dict], list[np.ndarray]]:
    z = np.load(work_dir / "clips.npz")
    audio, offsets = z["audio"], z["offsets"]
    with open(work_dir / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = [audio[offsets[i] : offsets[i + 1]].astype(np.float32) / 32768.0 for i in range(len(rows))]
    return rows, clips


def synthesize_realistic_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generate deterministic multi-type noise (pink + white + amplitude-modulated babble band)."""
    white = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    # Pink-ish 1/f filter
    b_pink, a_pink = butter(1, 1000.0 / (0.5 * SR), btype="low")
    pink = lfilter(b_pink, a_pink, white).astype(np.float32)
    # Speech-band modulated babble texture (300-3400 Hz)
    b_bab, a_bab = butter(2, [300.0 / (0.5 * SR), 3400.0 / (0.5 * SR)], btype="band")
    babble = lfilter(b_bab, a_bab, rng.normal(0.0, 1.0, size=n_samples)).astype(np.float32)
    t = np.arange(n_samples, dtype=np.float32) / SR
    mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rng.uniform(2.5, 5.5)) * t)
    mix = 0.45 * pink + 0.25 * white + 0.30 * (babble * mod)
    mix = mix / (float(np.sqrt(np.mean(mix**2))) + 1e-8)
    return mix.astype(np.float32)


def add_noise_at_snr(clean: np.ndarray, snr_db: float | None, rng: np.random.Generator, ext_noises: list[np.ndarray] | None = None) -> np.ndarray:
    if snr_db is None:
        return clean
    sig_rms = float(np.sqrt(np.mean(clean**2) + 1e-9))
    if ext_noises:
        n_clip = ext_noises[int(rng.integers(0, len(ext_noises)))]
        if len(n_clip) >= len(clean):
            s = int(rng.integers(0, len(n_clip) - len(clean) + 1))
            noise = n_clip[s : s + len(clean)].astype(np.float32)
        else:
            reps = int(np.ceil(len(clean) / max(1, len(n_clip))))
            noise = np.tile(n_clip, reps)[: len(clean)].astype(np.float32)
        noise = noise / (float(np.sqrt(np.mean(noise**2))) + 1e-8)
    else:
        noise = synthesize_realistic_noise(len(clean), rng)
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return np.clip(clean + noise * noise_rms, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def run_fairness_audit(rows: list[dict], clips: list[np.ndarray], cv_dir: Path, device: torch.device) -> dict:
    oof_records: list[dict] = []
    for fold in range(5):
        ckpt = cv_dir / f"fold_{fold}" / "checkpoint.pt"
        model, _ = load_checkpoint(ckpt, device=device)
        fold_rows = [r for r in rows if int(r["fold"]) == fold]
        xs = np.stack([fit_window(clips[int(r["idx"])], WIN, rng=None) for r in fold_rows])

        w_cos_all, r_cos_all = [], []
        for i in range(0, len(xs), 128):
            out = model(torch.from_numpy(xs[i : i + 128]).to(device))
            w_cos_all.append(out["word_cos"].detach().cpu().numpy())
            r_cos_all.append(out["root_cos"].detach().cpu().numpy())
        w_cos = np.concatenate(w_cos_all, axis=0)
        r_cos = np.concatenate(r_cos_all, axis=0)

        for i, r in enumerate(fold_rows):
            dec = model.calibrator.decide(
                word_cos=w_cos[i],
                root_cos=r_cos[i],
                word_names=model.word_names,
                root_names=model.root_names,
                word_to_roots=model.word_to_roots,
            )
            pred_w = model.word_names[int(np.argmax(w_cos[i]))]
            oof_records.append(
                {
                    "gender": r["gender"].strip() or "Unknown",
                    "district": normalize_district(r["district"]),
                    "unseen_group": r["unseen_group"],
                    "label": r["label"],
                    "closed_correct": int(pred_w == r["label"]) if r["unseen_group"] == "seen" else None,
                    "decision": dec["decision"],
                }
            )
        if device.type == "mps":
            torch.mps.empty_cache()

    def summarize(sub: list[dict]) -> dict:
        seen = [x for x in sub if x["unseen_group"] == "seen"]
        rel = [x for x in sub if x["unseen_group"] == "unseen_related"]
        close = [x for x in sub if x["unseen_group"] == "close_word"]
        out: dict[str, float | int | None] = {"n_total": len(sub), "n_seen": len(seen), "n_close": len(close), "n_unseen_related": len(rel)}
        out["closed_seen_word_accuracy"] = round(float(np.mean([x["closed_correct"] for x in seen])), 4) if seen else None
        out["tristate_seen_abusive_recall"] = round(float(np.mean([x["decision"] != "NON_ABUSIVE" for x in seen])), 4) if seen else None
        out["close_word_rejection_rate"] = round(float(np.mean([x["decision"] == "NON_ABUSIVE" for x in close])), 4) if close else None
        out["unseen_related_flagged_recall"] = round(float(np.mean([x["decision"] != "NON_ABUSIVE" for x in rel])), 4) if rel else None
        return out

    by_gender = {g: summarize([x for x in oof_records if x["gender"] == g]) for g in sorted({x["gender"] for x in oof_records})}
    by_region_binary = {
        "Dhaka": summarize([x for x in oof_records if x["district"] == "Dhaka"]),
        "Non-Dhaka": summarize([x for x in oof_records if x["district"] != "Dhaka"]),
    }
    dist_counts: dict[str, list[dict]] = defaultdict(list)
    for x in oof_records:
        dist_counts[x["district"]].append(x)
    by_district = {d: summarize(lst) for d, lst in sorted(dist_counts.items(), key=lambda kv: -len(kv[1])) if len(lst) >= 50}

    return {
        "total_oof_clips": len(oof_records),
        "overall": summarize(oof_records),
        "by_gender": by_gender,
        "by_dhaka_vs_non_dhaka": by_region_binary,
        "by_district_min50": by_district,
    }


@torch.no_grad()
def run_snr_stress_test(
    rows: list[dict],
    clips: list[np.ndarray],
    gabor_ckpt: Path,
    logmel_ckpt: Path,
    device: torch.device,
    noise_dir: Path | None = None,
) -> dict:
    fold0_rows = [r for r in rows if int(r["fold"]) == 0]
    clean_clips = [fit_window(clips[int(r["idx"])], WIN, rng=None) for r in fold0_rows]
    ext_noises = [load_wav(p, SR) for p in sorted(noise_dir.rglob("*.wav"))] if (noise_dir and noise_dir.exists()) else None

    snr_levels: list[float | None] = [None, 20.0, 10.0, 5.0, 0.0]
    results: dict[str, list[dict]] = {}

    for model_tag, ckpt_path in [("gabor_full_mil", gabor_ckpt), ("logmel_ablation", logmel_ckpt)]:
        model, _ = load_checkpoint(ckpt_path, device=device)
        curve = []
        for snr in snr_levels:
            rng = np.random.default_rng(1234)
            noisy_batch = np.stack([add_noise_at_snr(c, snr, rng, ext_noises) for c in clean_clips])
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
        results[model_tag] = curve
        if device.type == "mps":
            torch.mps.empty_cache()
    return results


@torch.no_grad()
def run_streaming_evaluation(rows: list[dict], clips: list[np.ndarray], fold0_ckpt: Path, device: torch.device) -> dict:
    model, _ = load_checkpoint(fold0_ckpt, device=device)
    fold0_ab_spks = sorted({r["speaker"].lstrip("a") for r in rows if int(r["fold"]) == 0 and r["set"] == "abusive"}, key=int)

    raw_files = sorted(RAW_DIR.glob("*.wav")) if RAW_DIR.exists() else []
    heldout_raw = []
    for p in raw_files:
        m = re.match(r"^(\d+)", p.name)
        if m and m.group(1) in set(fold0_ab_spks):
            heldout_raw.append(p)

    raw_results = []
    total_raw_sec = 0.0
    total_ab_events = 0
    total_susp_events = 0
    for p in heldout_raw[:5]:
        wav = load_wav(p, SR)
        dur = len(wav) / SR
        total_raw_sec += dur
        events = stream_detect(model, wav, hop_s=0.1, min_hits=3, device=device)
        n_ab = sum(1 for e in events if e["decision"] == "ABUSIVE")
        n_su = sum(1 for e in events if e["decision"] == "SUSPECTED_UNSEEN")
        total_ab_events += n_ab
        total_susp_events += n_su
        raw_results.append(
            {
                "file": p.name,
                "duration_sec": round(dur, 1),
                "total_events": len(events),
                "abusive_events": n_ab,
                "suspected_unseen_events": n_su,
            }
        )

    # Concatenate Fold 0 close-word clips with 1.0 s silence pauses for FAPM/FAPH
    close_rows = [r for r in rows if int(r["fold"]) == 0 and r["set"] == "close_word"]
    pause = np.zeros(SR, dtype=np.float32)
    stream_parts = []
    for r in close_rows:
        stream_parts.append(clips[int(r["idx"])])
        stream_parts.append(pause)
    close_stream = np.concatenate(stream_parts)
    close_dur_min = len(close_stream) / SR / 60.0
    close_events = stream_detect(model, close_stream, hop_s=0.1, min_hits=3, device=device)
    fapm = len(close_events) / max(1e-6, close_dur_min)

    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "raw_recordings_evaluated": len(raw_results),
        "raw_total_duration_min": round(total_raw_sec / 60.0, 2),
        "raw_total_abusive_events": total_ab_events,
        "raw_total_suspected_unseen_events": total_susp_events,
        "raw_per_file": raw_results,
        "close_word_stream_clips": len(close_rows),
        "close_word_stream_min": round(close_dur_min, 2),
        "close_word_false_alarm_events": len(close_events),
        "close_word_fapm": round(float(fapm), 2),
        "close_word_faph": round(float(fapm * 60.0), 1),
    }


@torch.no_grad()
def dump_interpretability(rows: list[dict], clips: list[np.ndarray], fold0_ckpt: Path, out_dir: Path, device: torch.device) -> dict:
    model, _ = load_checkpoint(fold0_ckpt, device=device)
    init_fb = ParametricGaborFilterbank(n_filters=model.config["n_filters"])
    init_params = init_fb.get_physical_params()
    learned_params = model.frontend.get_physical_params() if hasattr(model.frontend, "get_physical_params") else {}

    gabor_info = {
        "init_f_c_hz": init_params["f_c_hz"],
        "init_sigma_ms": init_params["sigma_ms"],
        "learned_f_c_hz": learned_params.get("f_c_hz", []),
        "learned_sigma_ms": learned_params.get("sigma_ms", []),
    }
    (out_dir / "gabor_params.json").write_text(json.dumps(gabor_info, indent=2) + "\n", encoding="utf-8")

    fold0_rows = [r for r in rows if int(r["fold"]) == 0]
    xs = np.stack([fit_window(clips[int(r["idx"])], WIN, rng=None) for r in fold0_rows])
    z_words, root_cos_all, word_cos_all = [], [], []
    for i in range(0, len(xs), 128):
        out = model(torch.from_numpy(xs[i : i + 128]).to(device))
        z_words.append(out["z_word"].detach().cpu().numpy())
        root_cos_all.append(out["root_cos"].detach().cpu().numpy())
        word_cos_all.append(out["word_cos"].detach().cpu().numpy())

    np.savez(
        out_dir / "interpretability_data.npz",
        z_word=np.concatenate(z_words, axis=0),
        root_cos=np.concatenate(root_cos_all, axis=0),
        word_cos=np.concatenate(word_cos_all, axis=0),
        unseen_group=np.array([r["unseen_group"] for r in fold0_rows]),
        gender=np.array([r["gender"] for r in fold0_rows]),
    )
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"n_filters": len(gabor_info["learned_f_c_hz"]), "n_fold0_embeddings": len(fold0_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProtoDhoni Q2 journal analyses.")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--cv-dir", type=Path, default=ROOT / "work" / "cv_t2")
    parser.add_argument("--logmel-ckpt", type=Path, default=ROOT / "work" / "ablations_t2_f0" / "logmel" / "checkpoint.pt")
    parser.add_argument("--noise-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.work_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    rows, clips = load_cache(args.work_dir)

    print("1/4 Running 5-fold out-of-fold fairness audit...")
    fairness = run_fairness_audit(rows, clips, args.cv_dir, device)
    (out_dir / "fairness_report.json").write_text(json.dumps(fairness, indent=2) + "\n", encoding="utf-8")

    print("2/4 Running Clean -> 0 dB SNR stress test...")
    snr = run_snr_stress_test(rows, clips, args.cv_dir / "fold_0" / "checkpoint.pt", args.logmel_ckpt, device, args.noise_dir)
    (out_dir / "snr_stress_report.json").write_text(json.dumps(snr, indent=2) + "\n", encoding="utf-8")

    print("3/4 Running continuous streaming & close-word FAPM evaluation...")
    streaming = run_streaming_evaluation(rows, clips, args.cv_dir / "fold_0" / "checkpoint.pt", device)
    (out_dir / "streaming_report.json").write_text(json.dumps(streaming, indent=2) + "\n", encoding="utf-8")

    print("4/4 Dumping Gabor parameters & hyperspherical embeddings...")
    interp = dump_interpretability(rows, clips, args.cv_dir / "fold_0" / "checkpoint.pt", out_dir, device)

    print("Analysis complete:", json.dumps({"fairness_overall": fairness["overall"], "streaming": {k: streaming[k] for k in ["raw_recordings_evaluated", "raw_total_duration_min", "raw_total_abusive_events", "raw_total_suspected_unseen_events", "close_word_fapm"]}, "interp": interp}, indent=2))


if __name__ == "__main__":
    main()
