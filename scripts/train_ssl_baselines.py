"""Memory-bounded SSL baselines (Whisper-small encoder, Meta MMS-300M) on Apple M4 MPS.

Performs single-pass frozen feature extraction (batch=4 for Whisper-small, batch=16 for MMS-300M),
frees the foundation backbone, then trains a 2-layer Transformer + Attentive Adapter Head (30 epochs)
and exports cached `teacher_logits.npz` for the `+ SSL Distillation` ablation.

Usage:
    python scripts/train_ssl_baselines.py --model whisper_small --track 2 --fold 0
    python scripts/train_ssl_baselines.py --model mms_300m --track 2 --fold 0
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    WhisperFeatureExtractor,
    WhisperModel,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import SR, WIN, fit_window, pick_device  # noqa: E402


class TransformerAdapterClassifier(nn.Module):
    """2-Layer Transformer Adapter + Attentive Pooling Head over frozen SSL frame representations."""

    def __init__(self, in_dim: int, n_classes: int, d_proj: int = 256, nhead: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_proj, bias=False),
            nn.LayerNorm(d_proj),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_proj,
            nhead=nhead,
            dim_feedforward=d_proj * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn = nn.Sequential(
            nn.Linear(d_proj, d_proj // 4),
            nn.Tanh(),
            nn.Linear(d_proj // 4, 1),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_proj * 2, n_classes)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(feats.float())
        h = self.encoder(h)
        alpha = torch.softmax(self.attn(h).squeeze(-1), dim=-1).unsqueeze(-1)
        mu = (h * alpha).sum(dim=1)
        var = ((h - mu.unsqueeze(1)).pow(2) * alpha).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        return self.fc(self.drop(torch.cat([mu, std], dim=-1)))


def load_baad_cache(work_dir: Path) -> tuple[list[dict], list[np.ndarray]]:
    z = np.load(work_dir / "clips.npz")
    audio, offsets = z["audio"], z["offsets"]
    with open(work_dir / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = [audio[offsets[i] : offsets[i + 1]].astype(np.float32) / 32768.0 for i in range(len(rows))]
    return rows, clips


@torch.no_grad()
def extract_ssl_features(
    model_name: str,
    wavs: list[np.ndarray],
    device: torch.device,
    log_fn,
) -> tuple[np.ndarray, int]:
    """Extract float16 frame features in one pass, then free the foundation backbone."""
    if model_name == "whisper_small":
        extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
        full = WhisperModel.from_pretrained("openai/whisper-small")
        backbone = full.encoder.to(device).eval()
        del full
        total_params = sum(p.numel() for p in backbone.parameters())
        bs = 4
    else:
        extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/mms-300m")
        backbone = Wav2Vec2Model.from_pretrained("facebook/mms-300m").to(device).eval()
        total_params = sum(p.numel() for p in backbone.parameters())
        bs = 16

    log_fn(f"Extracting {model_name} features for {len(wavs)} clips (batch_size={bs}, device={device})...")
    chunks: list[np.ndarray] = []
    for i in range(0, len(wavs), bs):
        batch = wavs[i : i + bs]
        if model_name == "whisper_small":
            inp = extractor(batch, sampling_rate=SR, return_tensors="pt").input_features.to(device)
            hs = backbone(inp).last_hidden_state[:, :80, :]  # active [0, 1.6s] frames
        else:
            inp = extractor(batch, sampling_rate=SR, return_tensors="pt", padding=True).input_values.to(device)
            out = backbone(inp, output_hidden_states=True)
            # Average middle-upper phonetic transformer layers (12-18) for wav2vec2/MMS speech features
            hs = torch.stack(out.hidden_states[12:19], dim=0).mean(dim=0)
        chunks.append(hs.detach().cpu().to(torch.float16).numpy())
        if (i // bs + 1) % 125 == 0 or (i + bs) >= len(wavs):
            log_fn(f"  extracted {min(i + bs, len(wavs))}/{len(wavs)} clips")
            if device.type == "mps":
                torch.mps.empty_cache()

    del backbone, extractor
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    return np.concatenate(chunks, axis=0), total_params


def evaluate_probs(probs: np.ndarray, rows: list[dict], word_names: list[str], other_idx: int, tau_abusive: float) -> dict:
    abusive_scores = 1.0 - probs[:, other_idx]
    seen_true, seen_pred = [], []
    seen_flagged, close_rejected, n_close = 0, 0, 0
    rel_flagged, n_rel, unrel_flagged, n_unrel = 0, 0, 0, 0
    ab_bin_labels = []

    for i, r in enumerate(rows):
        is_flagged = float(abusive_scores[i]) >= tau_abusive
        ab_bin_labels.append(int(r["is_abusive"]))
        grp = r["unseen_group"]
        if grp == "seen":
            seen_true.append(r["label"])
            seen_pred.append(word_names[int(np.argmax(probs[i, :other_idx]))])
            if is_flagged:
                seen_flagged += 1
        elif grp == "unseen_related":
            n_rel += 1
            if is_flagged:
                rel_flagged += 1
        elif grp == "unseen_unrelated":
            n_unrel += 1
            if is_flagged:
                unrel_flagged += 1
        elif grp == "close_word":
            n_close += 1
            if not is_flagged:
                close_rejected += 1

    seen_acc = float(np.mean([t == p for t, p in zip(seen_true, seen_pred)])) if seen_true else 0.0
    seen_f1 = float(f1_score(seen_true, seen_pred, average="macro", zero_division=0)) if seen_true else 0.0
    auroc = float(roc_auc_score(ab_bin_labels, abusive_scores)) if len(set(ab_bin_labels)) > 1 else 0.0
    out = {
        "n_test_clips": len(rows),
        "closed_seen_word_accuracy": round(seen_acc, 4),
        "closed_seen_macro_f1": round(seen_f1, 4),
        "abusive_recall_at_calibrated_tau": round(seen_flagged / max(1, len(seen_true)), 4),
        "close_word_rejection_rate": round(close_rejected / max(1, n_close), 4),
        "close_word_false_alarm_rate": round(1.0 - close_rejected / max(1, n_close), 4),
        "binary_auroc": round(auroc, 4),
        "tau_abusive": round(float(tau_abusive), 4),
    }
    if n_rel > 0:
        out["unseen_related_flagged_recall"] = round(rel_flagged / n_rel, 4)
    if n_unrel > 0:
        out["unseen_unrelated_flagged_recall"] = round(unrel_flagged / n_unrel, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Adapter SSL baselines (Whisper-small, MMS-300M) on BAAD-Clean.")
    parser.add_argument("--model", choices=["whisper_small", "mms_300m"], required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], default=2)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2, 3, 4], default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.work_dir / "baselines_t2_f0" / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "train.log", "w", encoding="utf-8")

    def log_fn(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()

    rows, clips = load_baad_cache(args.work_dir)
    test_fold = args.fold
    val_fold = (args.fold + 1) % 5
    train_folds = {0, 1, 2, 3, 4} - {test_fold, val_fold}

    def in_track_train(r: dict) -> bool:
        if args.track == 2 and r["is_abusive"] == "1" and r["unseen_group"] != "seen":
            return False
        return True

    train_rows = [r for r in rows if int(r["fold"]) in train_folds and in_track_train(r)]
    val_rows = [r for r in rows if int(r["fold"]) == val_fold and in_track_train(r)]
    test_rows = [r for r in rows if int(r["fold"]) == test_fold]

    word_names = sorted({r["label"] for r in train_rows if r["is_abusive"] == "1"})
    word2idx = {w: i for i, w in enumerate(word_names)}
    other_idx = len(word_names)
    n_classes = other_idx + 1

    all_eval_rows = train_rows + val_rows + test_rows
    all_wavs = [fit_window(clips[int(r["idx"])], WIN, rng=None) for r in all_eval_rows]

    t0 = time.time()
    all_feats, backbone_params = extract_ssl_features(args.model, all_wavs, device, log_fn)
    n_tr, n_va = len(train_rows), len(val_rows)
    tr_feats = all_feats[:n_tr]
    va_feats = all_feats[n_tr : n_tr + n_va]
    te_feats = all_feats[n_tr + n_va :]

    tr_y = np.array([word2idx[r["label"]] if r["is_abusive"] == "1" else other_idx for r in train_rows], dtype=np.int64)
    va_y = np.array([word2idx[r["label"]] if r["is_abusive"] == "1" else other_idx for r in val_rows], dtype=np.int64)

    # Add synthetic silence feature rows matching negative silence distribution
    rng = np.random.default_rng(args.seed)
    n_sil = max(48, int(0.12 * sum(1 for r in train_rows if r["is_abusive"] == "0")))
    sil_feats = (rng.normal(0.0, 0.02, size=(n_sil, tr_feats.shape[1], tr_feats.shape[2]))).astype(np.float16)
    sil_y = np.full(n_sil, other_idx, dtype=np.int64)

    tr_ds = TensorDataset(torch.from_numpy(np.concatenate([tr_feats, sil_feats], axis=0)), torch.from_numpy(np.concatenate([tr_y, sil_y])))
    va_ds = TensorDataset(torch.from_numpy(va_feats))
    te_ds = TensorDataset(torch.from_numpy(te_feats))

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False)
    tr_clean_loader = DataLoader(TensorDataset(torch.from_numpy(tr_feats)), batch_size=args.batch_size, shuffle=False)

    adapter = TransformerAdapterClassifier(in_dim=tr_feats.shape[2], n_classes=n_classes).to(device)
    adapter_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    log_fn(f"{args.model} | backbone_params={backbone_params:,} adapter_params={adapter_params:,} feat_shape={tr_feats.shape[1:]}")

    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    best_score, best_epoch, best_state = -1.0, 0, None

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        ep_loss, n_b = 0.0, 0
        for fx, fy in tr_loader:
            opt.zero_grad(set_to_none=True)
            # Light feature Gaussian jitter regularization during training
            fx_d = fx.to(device).float() + 0.02 * torch.randn_like(fx, device=device, dtype=torch.float32)
            logits = adapter(fx_d)
            loss = F.cross_entropy(logits, fy.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()

        adapter.eval()
        with torch.no_grad():
            v_probs = np.concatenate([torch.softmax(adapter(fx[0].to(device)), dim=-1).cpu().numpy() for fx in va_loader], axis=0)
        ab_m = va_y < other_idx
        neg_m = va_y == other_idx
        val_acc = float(np.mean(np.argmax(v_probs[ab_m, :other_idx], axis=1) == va_y[ab_m])) if ab_m.any() else 0.0
        val_neg = float(np.mean(np.argmax(v_probs[neg_m], axis=1) == other_idx)) if neg_m.any() else 1.0
        score = 0.7 * val_acc + 0.3 * val_neg
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        if epoch % 5 == 0 or epoch == args.epochs:
            log_fn(f"Epoch {epoch:02d}/{args.epochs:02d} | loss={ep_loss / max(1, n_b):.4f} | val_acc={val_acc:.3f} val_neg={val_neg:.3f}")

    if best_state is not None:
        adapter.load_state_dict(best_state)
        adapter.to(device)
    adapter.eval()

    with torch.no_grad():
        tr_logits = np.concatenate([adapter(fx[0].to(device)).cpu().numpy() for fx in tr_clean_loader], axis=0)
        va_logits = np.concatenate([adapter(fx[0].to(device)).cpu().numpy() for fx in va_loader], axis=0)
        te_logits = np.concatenate([adapter(fx[0].to(device)).cpu().numpy() for fx in te_loader], axis=0)

    def softmax_np(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    va_probs = softmax_np(va_logits)
    te_probs = softmax_np(te_logits)

    val_neg_mask = np.array([r["is_abusive"] == "0" for r in val_rows])
    val_ab_scores = 1.0 - va_probs[:, other_idx]
    tau_ab = float(np.quantile(val_ab_scores[val_neg_mask], 0.94)) if val_neg_mask.any() else 0.5

    metrics = evaluate_probs(te_probs, test_rows, word_names, other_idx, tau_ab)
    metrics.update(
        {
            "model": args.model,
            "device": str(device),
            "track": args.track,
            "fold": args.fold,
            "n_params": backbone_params + adapter_params,
            "backbone_params": backbone_params,
            "adapter_params": adapter_params,
            "best_epoch": best_epoch,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_idxs = np.array([int(r["idx"]) for r in all_eval_rows], dtype=np.int64)
    all_word_logits = np.concatenate([tr_logits[:, :other_idx], va_logits[:, :other_idx], te_logits[:, :other_idx]], axis=0).astype(np.float32)
    np.savez(out_dir / "teacher_logits.npz", idx=all_idxs, word_logits=all_word_logits)

    if device.type == "mps":
        torch.mps.empty_cache()

    log_fn(json.dumps(metrics, ensure_ascii=False, indent=2))
    log_file.close()


if __name__ == "__main__":
    main()
