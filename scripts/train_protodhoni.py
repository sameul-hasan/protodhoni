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
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_audit.root_taxonomy import ROOT_NAMES  # noqa: E402
from protodhoni.audio import WIN, augment_waveform, fit_window, pick_device  # noqa: E402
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
    ) -> None:
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.items: list[tuple[np.ndarray | None, int, np.ndarray, int]] = []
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
            self.items.append((clips[idx], w_idx, r_vec, is_ab))

        for _ in range(n_silence):
            self.items.append((None, -1, np.zeros(n_roots, dtype=np.float32), 0))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        wav, w_idx, r_vec, is_ab = self.items[i]
        if wav is None:
            noise_std = float(self.rng.uniform(1e-4, 1e-2))
            x = self.rng.normal(0.0, noise_std, size=WIN).astype(np.float32)
            x = np.clip(x, -1.0, 1.0)
        elif self.train:
            x = augment_waveform(wav, self.rng)
        else:
            x = fit_window(wav, WIN, rng=None)
        return torch.from_numpy(x), w_idx, torch.from_numpy(r_vec), is_ab


@torch.no_grad()
def extract_embeddings(
    model: ProtoDhoni,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_w_cos, all_r_cos, all_w_tgt, all_is_ab, all_has_root = [], [], [], [], []
    for x, w_tgt, r_tgt, is_ab in loader:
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

        grp = r["unseen_group"]
        if grp == "seen":
            seen_true.append(r["label"])
            seen_pred_word.append(model.word_names[int(np.argmax(w_cos[i]))])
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
    n_close = max(1, sum(close_states.values()))
    n_rel = sum(unseen_rel_states.values())
    n_unrel = sum(unseen_unrel_states.values())

    seen_acc = float(np.mean([t == p for t, p in zip(seen_true, seen_pred_word)])) if seen_true else 0.0
    seen_f1 = float(f1_score(seen_true, seen_pred_word, average="macro", zero_division=0)) if seen_true else 0.0
    auroc_w = float(roc_auc_score(ab_binary_labels, ab_scores_word)) if len(set(ab_binary_labels)) > 1 else 0.0
    auroc_c = float(roc_auc_score(ab_binary_labels, ab_scores_comb)) if len(set(ab_binary_labels)) > 1 else 0.0

    metrics = {
        "n_test_clips": len(rows),
        "n_seen_abusive": len(seen_true),
        "n_close_words": sum(close_states.values()),
        "closed_seen_word_accuracy": round(seen_acc, 4),
        "closed_seen_macro_f1": round(seen_f1, 4),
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

    n_silence = max(64, int(0.15 * sum(1 for r in train_rows if r["is_abusive"] == "0")))
    train_ds = BAADDataset(train_rows, clips, word2idx, root2idx, train=True, n_silence=n_silence, seed=args.seed)
    val_ds = BAADDataset(val_rows, clips, word2idx, root2idx, train=False)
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
    print(
        f"ProtoDhoni | device={device} track={args.track} fold={args.fold} "
        f"frontend={args.frontend} params={n_params:,} seen_words={len(word_names)} "
        f"train={len(train_rows)}+{n_silence}sil val={len(val_rows)} test={len(test_rows)}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_score = -1.0
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, w_tgt, r_tgt, is_ab in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(x.to(device))
            loss, _ = model.head.compute_losses(
                z_word=out["z_word"],
                z_root=out["z_root"],
                word_targets=w_tgt.to(device),
                root_targets=r_tgt.to(device),
                is_abusive=is_ab.to(device),
                use_repulsion=not args.no_repulsion,
                use_roots=not args.no_roots,
            )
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

        print(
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

    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
