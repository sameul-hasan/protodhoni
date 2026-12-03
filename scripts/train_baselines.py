"""Unified baseline trainer & evaluator (MFCC+XGBoost, DS-CNN, MatchboxNet, BC-ResNet, ResNet-18).

Usage:
    python scripts/train_baselines.py --model bcresnet --track 2 --fold 0 --epochs 40
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fftpack import dct
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protodhoni.audio import WIN, augment_waveform, fit_window, pick_device  # noqa: E402
from protodhoni.baselines.models import build_baseline  # noqa: E402
from protodhoni.frontend import LogMelFrontend  # noqa: E402


def load_baad_cache(work_dir: Path) -> tuple[list[dict], list[np.ndarray]]:
    z = np.load(work_dir / "clips.npz")
    audio, offsets = z["audio"], z["offsets"]
    with open(work_dir / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = [audio[offsets[i] : offsets[i + 1]].astype(np.float32) / 32768.0 for i in range(len(rows))]
    return rows, clips


class BaselineDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        clips: list[np.ndarray],
        word2idx: dict[str, int],
        other_idx: int,
        train: bool,
        n_silence: int = 0,
        seed: int = 0,
    ) -> None:
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.items: list[tuple[np.ndarray | None, int]] = []
        for r in rows:
            idx = int(r["idx"])
            tgt = word2idx.get(r["label"], -1) if r["is_abusive"] == "1" else other_idx
            self.items.append((clips[idx], tgt))
        for _ in range(n_silence):
            self.items.append((None, other_idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        wav, tgt = self.items[i]
        if wav is None:
            x = np.clip(self.rng.normal(0.0, float(self.rng.uniform(1e-4, 1e-2)), size=WIN), -1.0, 1.0).astype(np.float32)
        elif self.train:
            x = augment_waveform(wav, self.rng)
        else:
            x = fit_window(wav, WIN, rng=None)
        return torch.from_numpy(x), tgt


def evaluate_baseline_probs(
    probs: np.ndarray,
    rows: list[dict],
    word_names: list[str],
    other_idx: int,
    tau_abusive: float,
) -> dict:
    abusive_scores = 1.0 - probs[:, other_idx]
    seen_true, seen_pred = [], []
    seen_flagged = 0
    close_rejected = 0
    n_close = 0
    rel_flagged, n_rel = 0, 0
    unrel_flagged, n_unrel = 0, 0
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


def extract_mfcc_features(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    mel_fe = LogMelFrontend(n_mels=64)
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            log_mel = mel_fe(x).numpy()  # (B, 64, T)
            mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :20, :]
            delta = np.diff(mfcc, axis=-1, prepend=mfcc[:, :, :1])
            vec = np.concatenate(
                [mfcc.mean(-1), mfcc.std(-1), delta.mean(-1), delta.std(-1)], axis=1
            )
            feats.append(vec.astype(np.float32))
            labels.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BAAD-Clean compact baselines.")
    parser.add_argument("--model", choices=["mfcc_xgb", "dscnn", "matchboxnet", "bcresnet", "resnet18"], required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], default=2)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2, 3, 4], default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.work_dir / "baselines" / f"{args.model}_t{args.track}_f{args.fold}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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

    n_silence = max(64, int(0.15 * sum(1 for r in train_rows if r["is_abusive"] == "0")))
    train_ds = BaselineDataset(train_rows, clips, word2idx, other_idx, train=True, n_silence=n_silence, seed=args.seed)
    val_ds = BaselineDataset(val_rows, clips, word2idx, other_idx, train=False)
    test_ds = BaselineDataset(test_rows, clips, word2idx, other_idx, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    t0 = time.time()
    if args.model == "mfcc_xgb":
        from xgboost import XGBClassifier

        x_tr, y_tr = extract_mfcc_features(DataLoader(train_ds, batch_size=128, shuffle=False))
        x_va, y_va = extract_mfcc_features(val_loader)
        x_te, _ = extract_mfcc_features(test_loader)
        clf = XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.8,
            n_jobs=4,
            random_state=args.seed,
            eval_metric="mlogloss",
        )
        clf.fit(x_tr, y_tr)
        val_probs = clf.predict_proba(x_va)
        test_probs = clf.predict_proba(x_te)
        n_params = 0
        device_str = "cpu"
        best_epoch = 0
    else:
        device = pick_device()
        device_str = str(device)
        model = build_baseline(args.model, n_classes=n_classes).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
        best_score, best_epoch, best_state = -1.0, 0, None

        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in train_loader:
                opt.zero_grad(set_to_none=True)
                logits, _ = model(x.to(device))
                loss = F.cross_entropy(logits, y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()

            model.eval()
            vp, vy = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    logits, _ = model(x.to(device))
                    vp.append(torch.softmax(logits, dim=-1).cpu().numpy())
                    vy.append(y.numpy())
            v_probs = np.concatenate(vp, axis=0)
            v_y = np.concatenate(vy, axis=0)
            ab_m = v_y < other_idx
            val_acc = float(np.mean(np.argmax(v_probs[ab_m, :other_idx], axis=1) == v_y[ab_m])) if ab_m.any() else 0.0
            neg_m = v_y == other_idx
            val_neg = float(np.mean(np.argmax(v_probs[neg_m], axis=1) == other_idx)) if neg_m.any() else 1.0
            score = 0.7 * val_acc + 0.3 * val_neg
            if score >= best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(device)
        model.eval()
        with torch.no_grad():
            val_probs = np.concatenate([torch.softmax(model(x.to(device))[0], dim=-1).cpu().numpy() for x, _ in val_loader])
            test_probs = np.concatenate([torch.softmax(model(x.to(device))[0], dim=-1).cpu().numpy() for x, _ in test_loader])
        torch.save({"model": args.model, "state_dict": best_state, "word_names": word_names}, out_dir / "checkpoint.pt")
        if device.type == "mps":
            torch.mps.empty_cache()

    val_neg_mask = np.array([r["is_abusive"] == "0" for r in val_rows])
    val_ab_scores = 1.0 - val_probs[:, other_idx]
    tau_ab = float(np.quantile(val_ab_scores[val_neg_mask], 0.94)) if val_neg_mask.any() else 0.5

    metrics = evaluate_baseline_probs(test_probs, test_rows, word_names, other_idx, tau_ab)
    metrics.update(
        {
            "model": args.model,
            "device": device_str,
            "track": args.track,
            "fold": args.fold,
            "n_params": n_params,
            "best_epoch": best_epoch,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
