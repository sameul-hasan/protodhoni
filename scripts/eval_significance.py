"""Compute exact paired McNemar significance tests on Track 2 Fold 0 predictions.

Compares ProtoDhoni against compact baselines (DS-CNN, BC-ResNet-4, MatchboxNet, ResNet-18)
and component ablations (Log-Mel, w/o Repulsion, Hardened ProtoDhoni) on:
  1. 824 seen abusive clips (closed-set word accuracy)
  2. 162 close non-abusive clips (tri-state NON_ABUSIVE rejection)

Usage:
    python scripts/eval_significance.py
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import WIN, fit_window, pick_device  # noqa: E402
from protodhoni.baselines.models import build_baseline  # noqa: E402
from protodhoni.model import load_checkpoint  # noqa: E402


def load_baad_fold0(work_dir: Path) -> tuple[list[dict], np.ndarray]:
    z = np.load(work_dir / "clips.npz")
    audio, offsets = z["audio"], z["offsets"]
    with open(work_dir / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["fold"]) == 0]
    xs = np.stack(
        [
            fit_window(audio[offsets[int(r["idx"])] : offsets[int(r["idx"]) + 1]].astype(np.float32) / 32768.0, WIN, rng=None)
            for r in rows
        ]
    )
    return rows, xs


@torch.no_grad()
def predict_protodhoni(ckpt_path: Path, rows: list[dict], xs: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model, _ = load_checkpoint(ckpt_path, device=device)
    w_cos_list, r_cos_list = [], []
    for i in range(0, len(xs), 128):
        out = model(torch.from_numpy(xs[i : i + 128]).to(device))
        w_cos_list.append(out["word_cos"].detach().cpu().numpy())
        r_cos_list.append(out["root_cos"].detach().cpu().numpy())
    w_cos = np.concatenate(w_cos_list, axis=0)
    r_cos = np.concatenate(r_cos_list, axis=0)

    seen_correct = []
    close_rejected = []
    for i, r in enumerate(rows):
        grp = r["unseen_group"]
        if grp == "seen":
            pred_w = model.word_names[int(np.argmax(w_cos[i]))]
            seen_correct.append(pred_w == r["label"])
        elif grp == "close_word":
            dec = model.calibrator.decide(w_cos[i], r_cos[i], model.word_names, model.root_names, model.word_to_roots)
            close_rejected.append(dec["decision"] == "NON_ABUSIVE")
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.asarray(seen_correct, dtype=bool), np.asarray(close_rejected, dtype=bool)


@torch.no_grad()
def predict_baseline_seen(ckpt_path: Path, rows: list[dict], xs: np.ndarray, device: torch.device) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    word_names: list[str] = ckpt["word_names"]
    other_idx = len(word_names)
    model = build_baseline(ckpt["model"], n_classes=other_idx + 1).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    logits_list = []
    for i in range(0, len(xs), 128):
        logits, _ = model(torch.from_numpy(xs[i : i + 128]).to(device))
        logits_list.append(logits.detach().cpu().numpy())
    logits_all = np.concatenate(logits_list, axis=0)

    seen_correct = []
    for i, r in enumerate(rows):
        if r["unseen_group"] == "seen":
            pred_w = word_names[int(np.argmax(logits_all[i, :other_idx]))]
            seen_correct.append(pred_w == r["label"])
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.asarray(seen_correct, dtype=bool)


def mcnemar_stats(ref_ok: np.ndarray, cmp_ok: np.ndarray, name: str) -> dict:
    assert len(ref_ok) == len(cmp_ok)
    n = len(ref_ok)
    n_11 = int(np.sum(ref_ok & cmp_ok))
    n_01 = int(np.sum(ref_ok & (~cmp_ok)))   # b: ProtoDhoni correct, comparator wrong
    n_10 = int(np.sum((~ref_ok) & cmp_ok))   # c: ProtoDhoni wrong, comparator correct
    n_00 = int(np.sum((~ref_ok) & (~cmp_ok)))
    discordant = n_01 + n_10
    if discordant > 0:
        p_val = float(binomtest(min(n_01, n_10), discordant, 0.5, alternative="two-sided").pvalue)
        chi2 = float(((abs(n_01 - n_10) - 1.0) ** 2) / discordant) if abs(n_01 - n_10) >= 1 else 0.0
    else:
        p_val = 1.0
        chi2 = 0.0
    return {
        "comparator": name,
        "n_clips": n,
        "protodhoni_acc": round(float(np.mean(ref_ok)), 4),
        "comparator_acc": round(float(np.mean(cmp_ok)), 4),
        "n_both_correct": n_11,
        "n_protodhoni_only_b": n_01,
        "n_comparator_only_c": n_10,
        "n_both_wrong": n_00,
        "discordant": discordant,
        "chi2_corrected": round(chi2, 4),
        "exact_p_value": p_val,
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired McNemar significance tests on Track 2 Fold 0.")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    args = parser.parse_args()

    device = pick_device()
    rows, xs = load_baad_fold0(args.work_dir)

    ref_ckpt = args.work_dir / "cv_t2" / "fold_0" / "checkpoint.pt"
    ref_seen, ref_close = predict_protodhoni(ref_ckpt, rows, xs, device)

    seen_tests = []
    for label, path in [
        ("DS-CNN", args.work_dir / "baselines_t2_f0" / "dscnn" / "checkpoint.pt"),
        ("BC-ResNet-4", args.work_dir / "baselines_t2_f0" / "bcresnet" / "checkpoint.pt"),
        ("MatchboxNet", args.work_dir / "baselines_t2_f0" / "matchboxnet" / "checkpoint.pt"),
        ("ResNet-18 (2D)", args.work_dir / "baselines_t2_f0" / "resnet18" / "checkpoint.pt"),
    ]:
        if path.exists():
            cmp_seen = predict_baseline_seen(path, rows, xs, device)
            seen_tests.append(mcnemar_stats(ref_seen, cmp_seen, label))

    close_tests = []
    for label, path in [
        ("Log-Mel Ablation", args.work_dir / "ablations_t2_f0" / "logmel" / "checkpoint.pt"),
        ("w/o Repulsion", args.work_dir / "ablations_t2_f0" / "no_repulsion" / "checkpoint.pt"),
        ("Hardened ProtoDhoni", args.work_dir / "ablations_t2_f0" / "hardened_fleurs_snr" / "checkpoint.pt"),
    ]:
        if path.exists():
            cmp_seen, cmp_close = predict_protodhoni(path, rows, xs, device)
            seen_tests.append(mcnemar_stats(ref_seen, cmp_seen, label))
            if label in ("w/o Repulsion", "Hardened ProtoDhoni"):
                close_tests.append(mcnemar_stats(ref_close, cmp_close, label))

    report = {
        "n_seen_clips": int(len(ref_seen)),
        "n_close_clips": int(len(ref_close)),
        "seen_word_mcnemar_vs_protodhoni": seen_tests,
        "close_word_rejection_mcnemar_vs_protodhoni": close_tests,
    }
    out_path = args.work_dir / "analysis" / "significance_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    log_path = args.work_dir / "logs" / "significance_eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    log_path.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
