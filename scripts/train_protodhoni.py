"""Train and evaluate ProtoDhoni on BAAD-Clean (Track 1 or Track 2, speaker-disjoint 5-fold CV).

Usage:
    python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 35 --out-dir work/t2_f0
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
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_audit.root_taxonomy import ROOT_NAMES  # noqa: E402
from protodhoni.audio import SR, WIN, augment_waveform, fit_window, load_wav, pick_device  # noqa: E402
from protodhoni.model import ProtoDhoni, save_checkpoint  # noqa: E402


def load_baad_cache(work_dir: Path) -> tuple[list[dict], list[np.ndarray]]:
    z = np.load(work_dir / "clips.npz")
    audio, offsets = z["audio"], z["offsets"]
    with open(work_dir / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = [audio[offsets[i] : offsets[i + 1]].astype(np.float32) / 32768.0 for i in range(len(rows))]
    return rows, clips


class BAADDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        clips: list[np.ndarray],
        word2idx: dict[str, int],
        root2idx: dict[str, int],
        train: bool,
        n_silence: int = 0,
        seed: int = 0,
        min_snr_db: float = 12.0,
        max_snr_db: float = 32.0,
        extra_neg_clips: list[np.ndarray] | None = None,
    ) -> None:
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.min_snr_db = min_snr_db
        self.max_snr_db = max_snr_db
        self.items: list[tuple[np.ndarray | None, int, np.ndarray, int, int]] = []
        n_roots = len(root2idx)

        for r in rows:
            idx = int(r["idx"])
            is_ab = int(r["is_abusive"])
            w_idx = word2idx.get(r["label"], -1) if is_ab else -1
            r_vec = np.zeros(n_roots, dtype=np.float32)
            if r["roots"]:
                for rt in r["roots"].split("|"):
                    if rt in root2idx:
                        r_vec[root2idx[rt]] = 1.0
            self.items.append((clips[idx], w_idx, r_vec, is_ab, idx))

        for _ in range(n_silence):
            self.items.append((None, -1, np.zeros(n_roots, dtype=np.float32), 0, -1))

        if extra_neg_clips:
            zero_roots = np.zeros(n_roots, dtype=np.float32)
            for clip in extra_neg_clips:
                self.items.append((clip, -1, zero_roots, 0, -1))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, torch.Tensor, int, int]:
        wav, w_idx, r_vec, is_ab, raw_idx = self.items[i]
        if wav is None:
            noise_std = float(self.rng.uniform(1e-4, 1e-2))
            x = self.rng.normal(0.0, noise_std, size=WIN).astype(np.float32)
            x = np.clip(x, -1.0, 1.0)
        elif self.train:
            x = augment_waveform(wav, self.rng, min_snr_db=self.min_snr_db, max_snr_db=self.max_snr_db)
        else:
            x = fit_window(wav, WIN, rng=None)
        return torch.from_numpy(x), w_idx, torch.from_numpy(r_vec), is_ab, raw_idx


@torch.no_grad()
def extract_embeddings(
    model: ProtoDhoni,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_w_cos, all_r_cos, all_w_tgt, all_is_ab, all_has_root = [], [], [], [], []
    for x, w_tgt, r_tgt, is_ab, _ in loader:
        out = model(x.to(device))
        all_w_cos.append(out["word_cos"].detach().cpu().numpy())
        all_r_cos.append(out["root_cos"].detach().cpu().numpy())
        all_w_tgt.append(w_tgt.numpy())
        all_is_ab.append(is_ab.numpy())
        all_has_root.append((r_tgt.sum(dim=1) > 0).numpy())
    return (
        np.concatenate(all_w_cos, axis=0),
        np.concatenate(all_r_cos, axis=0),
        np.concatenate(all_w_tgt, axis=0),
        np.concatenate(all_is_ab, axis=0),
        np.concatenate(all_has_root, axis=0),
    )


def evaluate_tristate(
    model: ProtoDhoni,
    rows: list[dict],
    w_cos: np.ndarray,
    r_cos: np.ndarray,
) -> dict:
    seen_true, seen_pred_word = [], []
    seen_tristate = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0, "NON_ABUSIVE": 0}
    seen_exact_tristate = 0
    word_name_set = set(model.word_names)
    all_ab_true, all_ab_pred = [], []
    all_ab_exact_tristate = 0
    all_ab_flagged = 0
    unseen_rel_states = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0, "NON_ABUSIVE": 0}
    unseen_unrel_states = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0, "NON_ABUSIVE": 0}
    close_states = {"ABUSIVE": 0, "SUSPECTED_UNSEEN": 0, "NON_ABUSIVE": 0}

    ab_scores_word, ab_scores_comb, ab_binary_labels = [], [], []

    for i, r in enumerate(rows):
        dec = model.calibrator.decide(
            word_cos=w_cos[i],
            root_cos=r_cos[i],
            word_names=model.word_names,
            root_names=model.root_names,
            word_to_roots=model.word_to_roots,
            span_sec=None,
        )
        state = dec["decision"]
        w_max = float(w_cos[i].max())
        r_max = float(r_cos[i].max()) if len(r_cos[i]) else -1.0
        ab_scores_word.append(w_max)
        ab_scores_comb.append(max(w_max, r_max))
        ab_binary_labels.append(int(r["is_abusive"]))

        pred_word = model.word_names[int(np.argmax(w_cos[i]))]
        if int(r["is_abusive"]) == 1 and r["label"] in word_name_set:
            all_ab_true.append(r["label"])
            all_ab_pred.append(pred_word)
            if state == "ABUSIVE" and dec["word"] == r["label"]:
                all_ab_exact_tristate += 1
            if state in ("ABUSIVE", "SUSPECTED_UNSEEN"):
                all_ab_flagged += 1

        grp = r["unseen_group"]
        if grp == "seen":
            seen_true.append(r["label"])
            seen_pred_word.append(pred_word)
            seen_tristate[state] += 1
            if state == "ABUSIVE" and dec["word"] == r["label"]:
                seen_exact_tristate += 1
        elif grp == "unseen_related":
            unseen_rel_states[state] += 1
        elif grp == "unseen_unrelated":
            unseen_unrel_states[state] += 1
        elif grp == "close_word":
            close_states[state] += 1

    n_seen = max(1, len(seen_true))
    n_all_ab = max(1, len(all_ab_true))
    n_close = max(1, sum(close_states.values()))
    n_rel = sum(unseen_rel_states.values())
    n_unrel = sum(unseen_unrel_states.values())

    seen_acc = float(np.mean([t == p for t, p in zip(seen_true, seen_pred_word)])) if seen_true else 0.0
    seen_f1 = float(f1_score(seen_true, seen_pred_word, average="macro", zero_division=0)) if seen_true else 0.0
    all_ab_acc = float(np.mean([t == p for t, p in zip(all_ab_true, all_ab_pred)])) if all_ab_true else 0.0
    all_ab_f1 = float(f1_score(all_ab_true, all_ab_pred, average="macro", zero_division=0)) if all_ab_true else 0.0
    auroc_w = float(roc_auc_score(ab_binary_labels, ab_scores_word)) if len(set(ab_binary_labels)) > 1 else 0.0
    auroc_c = float(roc_auc_score(ab_binary_labels, ab_scores_comb)) if len(set(ab_binary_labels)) > 1 else 0.0

    metrics = {
        "n_test_clips": len(rows),
        "n_seen_abusive": len(seen_true),
        "n_all_trained_abusive": len(all_ab_true),
        "n_close_words": sum(close_states.values()),
        "closed_seen_word_accuracy": round(seen_acc, 4),
        "closed_seen_macro_f1": round(seen_f1, 4),
        "all_trained_word_accuracy": round(all_ab_acc, 4),
        "all_trained_macro_f1": round(all_ab_f1, 4),
        "all_trained_tristate_exact_acc": round(all_ab_exact_tristate / n_all_ab, 4),
        "all_trained_tristate_abusive_recall": round(all_ab_flagged / n_all_ab, 4),
        "tristate_seen_exact_word_acc": round(seen_exact_tristate / n_seen, 4),
        "tristate_seen_abusive_recall": round((seen_tristate["ABUSIVE"] + seen_tristate["SUSPECTED_UNSEEN"]) / n_seen, 4),
        "seen_state_counts": seen_tristate,
        "close_word_rejection_rate": round(close_states["NON_ABUSIVE"] / n_close, 4),
        "close_word_false_alarm_rate": round(1.0 - close_states["NON_ABUSIVE"] / n_close, 4),
        "close_state_counts": close_states,
        "binary_auroc_word": round(auroc_w, 4),
        "binary_auroc_combined": round(auroc_c, 4),
    }
    if n_rel > 0:
        metrics["n_unseen_related"] = n_rel
        metrics["unseen_related_state_counts"] = unseen_rel_states
        metrics["unseen_related_flagged_recall"] = round(
            (unseen_rel_states["SUSPECTED_UNSEEN"] + unseen_rel_states["ABUSIVE"]) / n_rel, 4
        )
        metrics["unseen_related_suspected_rate"] = round(unseen_rel_states["SUSPECTED_UNSEEN"] / n_rel, 4)
    if n_unrel > 0:
        metrics["n_unseen_unrelated"] = n_unrel
        metrics["unseen_unrelated_state_counts"] = unseen_unrel_states
        metrics["unseen_unrelated_flagged_recall"] = round(
            (unseen_unrel_states["SUSPECTED_UNSEEN"] + unseen_unrel_states["ABUSIVE"]) / n_unrel, 4
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ProtoDhoni on BAAD-Clean.")
    parser.add_argument("--track", type=int, choices=[1, 2], default=2)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2, 3, 4], default=0)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frontend", choices=["gabor", "logmel"], default="gabor")
    parser.add_argument("--no-repulsion", action="store_true")
    parser.add_argument("--no-roots", action="store_true")
    parser.add_argument("--no-evt", action="store_true")
    parser.add_argument("--distill-logits", type=Path, default=None, help="Optional teacher_logits.npz for SSL distillation ablation")
    parser.add_argument("--distill-alpha", type=float, default=0.3)
    parser.add_argument("--distill-temp", type=float, default=2.0)
    parser.add_argument("--min-snr-db", type=float, default=12.0)
    parser.add_argument("--max-snr-db", type=float, default=32.0)
    parser.add_argument("--extra-negatives-dir", type=Path, default=None, help="Directory of benign WAVs for open-speech regularization")
    parser.add_argument("--extra-neg-train-count", type=int, default=80)
    parser.add_argument("--extra-neg-val-count", type=int, default=20)
    parser.add_argument("--extra-neg-crops-per-file", type=int, default=6)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.work_dir / f"track{args.track}_fold{args.fold}_{args.frontend}")
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # Build seen abusive vocabulary & word-to-roots map
    word_names = sorted({r["label"] for r in train_rows if r["is_abusive"] == "1"})
    word2idx = {w: i for i, w in enumerate(word_names)}
    root_names = list(ROOT_NAMES)
    root2idx = {rt: i for i, rt in enumerate(root_names)}
    word_to_roots: dict[str, list[str]] = {}
    for r in train_rows:
        if r["is_abusive"] == "1" and r["roots"]:
            word_to_roots[r["label"]] = r["roots"].split("|")

    extra_train_clips: list[np.ndarray] = []
    extra_val_clips: list[np.ndarray] = []
    n_extra_train_files = 0
    if args.extra_negatives_dir is not None and args.extra_negatives_dir.exists():
        ext_wavs = sorted(args.extra_negatives_dir.glob("*.wav"))
        train_files = ext_wavs[: args.extra_neg_train_count]
        val_files = ext_wavs[args.extra_neg_train_count : args.extra_neg_train_count + args.extra_neg_val_count]
        n_extra_train_files = len(train_files)
        for p in train_files:
            wav = load_wav(p, target_sr=SR)
            if len(wav) > 0:
                for _ in range(args.extra_neg_crops_per_file):
                    extra_train_clips.append(wav)
        for p in val_files:
            wav = load_wav(p, target_sr=SR)
            if len(wav) == 0:
                continue
            if len(wav) <= WIN:
                extra_val_clips.append(fit_window(wav, WIN, rng=None))
            else:
                usable = len(wav) - WIN
                for frac in (0.0, 0.35, 0.70):
                    s = int(round(usable * frac))
                    extra_val_clips.append(wav[s : s + WIN].astype(np.float32, copy=False))

    n_silence = max(64, int(0.15 * sum(1 for r in train_rows if r["is_abusive"] == "0")))
    train_ds = BAADDataset(
        train_rows,
        clips,
        word2idx,
        root2idx,
        train=True,
        n_silence=n_silence,
        seed=args.seed,
        min_snr_db=args.min_snr_db,
        max_snr_db=args.max_snr_db,
        extra_neg_clips=extra_train_clips,
    )
    val_ds = BAADDataset(
        val_rows,
        clips,
        word2idx,
        root2idx,
        train=False,
        extra_neg_clips=extra_val_clips,
    )
    test_ds = BAADDataset(test_rows, clips, word2idx, root2idx, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = ProtoDhoni(
        word_names=word_names,
        root_names=root_names,
        word_to_roots=word_to_roots,
        frontend_type=args.frontend,
        use_evt=not args.no_evt,
        use_roots=not args.no_roots,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_path = out_dir / "train.log"
    log_file = open(log_path, "w", encoding="utf-8")

    def log_msg(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log_msg(
        f"ProtoDhoni | device={device} track={args.track} fold={args.fold} "
        f"frontend={args.frontend} params={n_params:,} seen_words={len(word_names)} "
        f"train={len(train_rows)}+{n_silence}sil+{len(extra_train_clips)}ext "
        f"val={len(val_rows)}+{len(extra_val_clips)}ext test={len(test_rows)} "
        f"snr=[{args.min_snr_db:.1f},{args.max_snr_db:.1f}]dB"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    teacher_map: dict[int, np.ndarray] | None = None
    if args.distill_logits is not None and args.distill_logits.exists():
        dz = np.load(args.distill_logits)
        teacher_map = {int(idx): dz["word_logits"][j] for j, idx in enumerate(dz["idx"]) if int(idx) >= 0}
        log_msg(f"Loaded {len(teacher_map)} cached teacher logits from {args.distill_logits}")

    best_score = -1.0
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, w_tgt, r_tgt, is_ab, raw_idx in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(x.to(device))
            loss, _ = model.head.compute_losses(
                z_word=out["z_word"],
                z_root_seq=out["z_root_seq"],
                word_targets=w_tgt.to(device),
                root_targets=r_tgt.to(device),
                is_abusive=is_ab.to(device),
                use_repulsion=not args.no_repulsion,
                use_roots=not args.no_roots,
            )
            if teacher_map is not None:
                raw_np = raw_idx.numpy()
                ab_np = is_ab.numpy()
                sel = [bi for bi in range(len(raw_np)) if ab_np[bi] == 1 and int(raw_np[bi]) in teacher_map]
                if sel:
                    t_mat = torch.from_numpy(np.stack([teacher_map[int(raw_np[bi])] for bi in sel])).to(device)
                    s_mat = model.head.arc_scale * out["word_cos"][sel]
                    temp = args.distill_temp
                    kl = F.kl_div(
                        F.log_softmax(s_mat / temp, dim=-1),
                        F.softmax(t_mat / temp, dim=-1),
                        reduction="batchmean",
                    ) * (temp * temp)
                    loss = loss + args.distill_alpha * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_loss += float(loss.detach().cpu())
            n_batches += 1
        scheduler.step()

        vw_cos, _, vw_tgt, vis_ab, _ = extract_embeddings(model, val_loader, device)
        ab_mask = vis_ab == 1
        neg_mask = vis_ab == 0
        val_acc = float(np.mean(np.argmax(vw_cos[ab_mask], axis=1) == vw_tgt[ab_mask])) if ab_mask.any() else 0.0
        val_neg_sep = float(np.mean(vw_cos[neg_mask].max(axis=1) < 0.40)) if neg_mask.any() else 1.0
        score = 0.7 * val_acc + 0.3 * val_neg_sep

        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        log_msg(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={ep_loss / max(1, n_batches):.4f} "
            f"| val_word_acc={val_acc:.3f} val_neg_sep={val_neg_sep:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Calibrate EVT tri-state thresholds on validation fold
    vw_cos, vr_cos, vw_tgt, vis_ab, v_has_root = extract_embeddings(model, val_loader, device)
    model.calibrator.fit(vw_cos, vr_cos, vw_tgt, vis_ab, val_has_root=v_has_root)

    # Evaluate on held-out test fold
    tw_cos, tr_cos, _, _, _ = extract_embeddings(model, test_loader, device)
    test_metrics = evaluate_tristate(model, test_rows, tw_cos, tr_cos)
    test_metrics.update(
        {
            "track": args.track,
            "fold": args.fold,
            "frontend": args.frontend,
            "use_repulsion": not args.no_repulsion,
            "use_roots": not args.no_roots,
            "use_evt": not args.no_evt,
            "min_snr_db": args.min_snr_db,
            "max_snr_db": args.max_snr_db,
            "extra_neg_train_files": n_extra_train_files,
            "extra_neg_val_clips": len(extra_val_clips),
            "n_params": n_params,
            "best_epoch": best_epoch,
            "elapsed_sec": round(time.time() - t0, 1),
            "calibrator": model.calibrator.to_dict(),
        }
    )

    save_checkpoint(model, out_dir / "checkpoint.pt", extra={"metrics": test_metrics})
    (out_dir / "metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if device.type == "mps":
        torch.mps.empty_cache()

    log_msg(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    log_file.close()


if __name__ == "__main__":
    main()
