"""Local MIL dual hyperspherical prototypes, close-word repulsion loss, and Weibull EVT tri-state calibration."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import weibull_min


class DualHypersphericalHead(nn.Module):
    """Word-level ArcFace prototypes (S_w) + Local MIL Top-K sub-word root prototypes (S_r) + close-word repulsion."""

    def __init__(
        self,
        n_words: int,
        n_roots: int,
        embed_dim: int = 192,
        arc_scale: float = 24.0,
        arc_margin: float = 0.25,
        root_scale: float = 12.0,
        root_bias: float = 0.30,
        root_pos_weight: float = 12.0,
        k_top: int = 8,
        tau_repel_w: float = 0.20,
        tau_repel_r: float = 0.18,
        tau_repel_r_peak: float = 0.28,
    ) -> None:
        super().__init__()
        self.n_words = n_words
        self.n_roots = n_roots
        self.arc_scale = arc_scale
        self.arc_margin = arc_margin
        self.root_scale = root_scale
        self.root_bias = root_bias
        self.root_pos_weight = root_pos_weight
        self.k_top = k_top
        self.tau_repel_w = tau_repel_w
        self.tau_repel_r = tau_repel_r
        self.tau_repel_r_peak = tau_repel_r_peak

        w = torch.empty(n_words, embed_dim, dtype=torch.float32)
        nn.init.orthogonal_(w)
        self.word_prototypes = nn.Parameter(F.normalize(w, p=2, dim=-1))

        r = torch.empty(n_roots, embed_dim, dtype=torch.float32)
        nn.init.orthogonal_(r)
        self.root_prototypes = nn.Parameter(F.normalize(r, p=2, dim=-1))

    def forward(
        self, z_word: torch.Tensor, z_root_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zw = F.normalize(z_word.float(), p=2, dim=-1)
        zr_seq = F.normalize(z_root_seq.float(), p=2, dim=-1)
        w = F.normalize(self.word_prototypes.float(), p=2, dim=-1)
        r = F.normalize(self.root_prototypes.float(), p=2, dim=-1)

        word_cos = torch.matmul(zw, w.t())  # (B, n_words)
        root_cos_seq = torch.matmul(zr_seq, r.t())  # (B, T_sub, n_roots)

        k = min(self.k_top, root_cos_seq.shape[1])
        root_cos = torch.topk(root_cos_seq, k=k, dim=1).values.mean(dim=1)  # (B, n_roots)

        best_r = root_cos.argmax(dim=-1)  # (B,)
        idx = best_r.view(-1, 1, 1).expand(-1, root_cos_seq.shape[1], 1)
        best_curve = torch.gather(root_cos_seq, dim=2, index=idx).squeeze(2)  # (B, T_sub)
        attn_root = torch.softmax(10.0 * best_curve, dim=-1)
        return word_cos, root_cos, root_cos_seq, attn_root

    def compute_losses(
        self,
        z_word: torch.Tensor,
        z_root_seq: torch.Tensor,
        word_targets: torch.Tensor,
        root_targets: torch.Tensor,
        is_abusive: torch.Tensor,
        use_repulsion: bool = True,
        use_roots: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        word_cos, root_cos, root_cos_seq, _ = self.forward(z_word, z_root_seq)
        device = word_cos.device

        loss_word = torch.tensor(0.0, device=device, dtype=torch.float32)
        loss_root = torch.tensor(0.0, device=device, dtype=torch.float32)
        loss_repel = torch.tensor(0.0, device=device, dtype=torch.float32)

        ab_mask = is_abusive > 0
        if ab_mask.any():
            cos_ab = word_cos[ab_mask]
            tgt_ab = word_targets[ab_mask]
            valid = tgt_ab >= 0
            if valid.any():
                cos_v = torch.clamp(cos_ab[valid], -1.0 + 1e-6, 1.0 - 1e-6)
                tgt_v = tgt_ab[valid]
                theta = torch.acos(cos_v)
                theta_m = torch.clamp(theta + self.arc_margin, max=math.pi - 1e-4)
                cos_m = torch.cos(theta_m)
                one_hot = F.one_hot(tgt_v, num_classes=self.n_words).float()
                logits = self.arc_scale * (one_hot * cos_m + (1.0 - one_hot) * cos_v)
                loss_word = F.cross_entropy(logits, tgt_v)

        if use_roots and self.n_roots > 0:
            root_logits = self.root_scale * (root_cos - self.root_bias)
            pos_w = torch.full((self.n_roots,), float(self.root_pos_weight), device=device, dtype=torch.float32)
            loss_root = F.binary_cross_entropy_with_logits(
                root_logits, root_targets.float(), pos_weight=pos_w
            )

        neg_mask = is_abusive == 0
        if use_repulsion and neg_mask.any():
            max_w = word_cos[neg_mask].max(dim=-1).values
            loss_w_rep = F.relu(max_w - self.tau_repel_w).pow(2).mean()
            if use_roots and self.n_roots > 0:
                max_r = root_cos[neg_mask].max(dim=-1).values
                peak_r = root_cos_seq[neg_mask].amax(dim=(1, 2))
                loss_r_rep = (
                    F.relu(max_r - self.tau_repel_r).pow(2).mean()
                    + 0.5 * F.relu(peak_r - self.tau_repel_r_peak).pow(2).mean()
                )
            else:
                loss_r_rep = torch.tensor(0.0, device=device, dtype=torch.float32)
            loss_repel = loss_w_rep + 0.75 * loss_r_rep

        total = loss_word + 0.6 * loss_root + 1.5 * loss_repel
        stats = {
            "loss_word": float(loss_word.detach().cpu()),
            "loss_root": float(loss_root.detach().cpu()),
            "loss_repel": float(loss_repel.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats


class EVTTriStateCalibrator:
    """Weibull EVT + Root Prototype calibrator for ABUSIVE / SUSPECTED_UNSEEN / NON_ABUSIVE."""

    def __init__(
        self,
        tau_word_cos: float = 0.45,
        tau_evt: float = 0.05,
        tau_root_unseen: float = 0.35,
        tau_open_cone: float = 0.38,
        use_evt: bool = True,
        use_roots: bool = True,
        global_weibull: tuple[float, float, float] | None = None,
        class_weibulls: dict[int, tuple[float, float, float]] | None = None,
    ) -> None:
        self.tau_word_cos = float(tau_word_cos)
        self.tau_evt = float(tau_evt)
        self.tau_root_unseen = float(tau_root_unseen)
        self.tau_open_cone = float(tau_open_cone)
        self.use_evt = bool(use_evt)
        self.use_roots = bool(use_roots)
        self.global_weibull = global_weibull
        self.class_weibulls = class_weibulls or {}

    @staticmethod
    def _fit_weibull_tail(distances: np.ndarray, tail_frac: float = 0.5) -> tuple[float, float, float] | None:
        if len(distances) < 5:
            return None
        sorted_d = np.sort(distances.astype(np.float64))
        tail_n = max(4, int(math.ceil(len(sorted_d) * tail_frac)))
        tail = sorted_d[-tail_n:]
        if np.std(tail) < 1e-6:
            return (2.0, float(tail.mean() - 0.05), 0.10)
        try:
            c, loc, scale = weibull_min.fit(tail, floc=float(tail[0] - 1e-3))
            if not (np.isfinite(c) and np.isfinite(loc) and np.isfinite(scale) and scale > 1e-6):
                return None
            return (float(c), float(loc), float(scale))
        except Exception:
            return None

    def fit(
        self,
        val_word_cos: np.ndarray,
        val_root_cos: np.ndarray,
        val_word_targets: np.ndarray,
        val_is_abusive: np.ndarray,
        val_has_root: np.ndarray | None = None,
        target_close_far: float = 0.06,
    ) -> "EVTTriStateCalibrator":
        ab_mask = val_is_abusive == 1
        neg_mask = val_is_abusive == 0

        ab_cos_all = val_word_cos[ab_mask]
        ab_tgt_all = val_word_targets[ab_mask]
        correct_dists = []
        per_class_dists: dict[int, list[float]] = {}
        for i in range(len(ab_cos_all)):
            tgt = int(ab_tgt_all[i])
            if tgt < 0:
                continue
            d = float(1.0 - ab_cos_all[i, tgt])
            per_class_dists.setdefault(tgt, []).append(d)
            if int(np.argmax(ab_cos_all[i])) == tgt:
                correct_dists.append(d)
        if len(correct_dists) < 10:
            correct_dists = [
                float(1.0 - ab_cos_all[i, int(ab_tgt_all[i])])
                for i in range(len(ab_cos_all))
                if ab_tgt_all[i] >= 0
            ]

        self.global_weibull = self._fit_weibull_tail(np.array(correct_dists, dtype=np.float64))
        self.class_weibulls = {}
        for cls_idx, ds in per_class_dists.items():
            if len(ds) >= 5:
                wb = self._fit_weibull_tail(np.array(ds, dtype=np.float64))
                if wb is not None:
                    self.class_weibulls[int(cls_idx)] = wb

        ab_max_w = ab_cos_all.max(axis=1) if len(ab_cos_all) else np.array([0.6])
        if val_has_root is not None and (ab_mask & val_has_root).any():
            root_pos_mask = ab_mask & val_has_root
        else:
            root_pos_mask = ab_mask

        if neg_mask.any():
            neg_max_w = val_word_cos[neg_mask].max(axis=1)
            neg_q_w = float(np.quantile(neg_max_w, 1.0 - target_close_far))
            ab_med_w = float(np.median(ab_max_w))
            self.tau_word_cos = float(np.clip(neg_q_w, 0.35, max(0.38, ab_med_w)))
            self.tau_open_cone = float(np.clip(0.88 * self.tau_word_cos, 0.25, self.tau_word_cos))

            if self.use_roots and val_root_cos.shape[1] > 0:
                neg_max_r = val_root_cos[neg_mask].max(axis=1)
                ab_max_r = val_root_cos[root_pos_mask].max(axis=1) if root_pos_mask.any() else np.array([0.55])
                neg_q_r = float(np.quantile(neg_max_r, 1.0 - target_close_far))
                ab_med_r = float(np.median(ab_max_r))
                self.tau_root_unseen = float(np.clip(neg_q_r, 0.22, max(0.28, ab_med_r)))
        else:
            self.tau_word_cos = float(np.clip(np.quantile(ab_max_w, 0.15), 0.35, 0.75))
            self.tau_open_cone = float(0.88 * self.tau_word_cos)
            if self.use_roots and val_root_cos.shape[1] > 0:
                ab_max_r = val_root_cos[root_pos_mask].max(axis=1)
                self.tau_root_unseen = float(np.clip(np.quantile(ab_max_r, 0.25), 0.22, 0.75))
        return self

    def evt_inclusion_prob(self, cls_idx: int, cos_val: float) -> float:
        wb = self.class_weibulls.get(cls_idx, self.global_weibull)
        if wb is None:
            return float(np.clip((cos_val + 1.0) * 0.5, 0.0, 1.0))
        c, loc, scale = wb
        d = 1.0 - float(cos_val)
        cdf = float(weibull_min.cdf(d, c, loc=loc, scale=scale))
        return float(np.clip(1.0 - cdf, 0.0, 1.0))

    def decide(
        self,
        word_cos: np.ndarray,
        root_cos: np.ndarray,
        word_names: list[str],
        root_names: list[str],
        word_to_roots: dict[str, list[str]],
        span_sec: list[float] | None = None,
    ) -> dict[str, Any]:
        best_w_idx = int(np.argmax(word_cos))
        best_w_cos = float(word_cos[best_w_idx])
        best_word = word_names[best_w_idx]

        best_r_idx = int(np.argmax(root_cos)) if len(root_cos) > 0 else -1
        best_r_cos = float(root_cos[best_r_idx]) if best_r_idx >= 0 else -1.0
        best_root = root_names[best_r_idx] if best_r_idx >= 0 else None

        evt_p = self.evt_inclusion_prob(best_w_idx, best_w_cos) if self.use_evt else 1.0
        word_pass = best_w_cos >= self.tau_word_cos and (not self.use_evt or evt_p >= self.tau_evt)

        root_pass = self.use_roots and best_r_cos >= self.tau_root_unseen
        cone_pass = best_w_cos >= self.tau_open_cone and (not self.use_evt or evt_p >= 0.02)

        if word_pass:
            cand_roots = word_to_roots.get(best_word, [])
            if cand_roots and len(root_names) > 0:
                idx_map = {r: i for i, r in enumerate(root_names)}
                valid_cands = [(float(root_cos[idx_map[r]]), r) for r in cand_roots if r in idx_map]
                matched_root = max(valid_cands)[1] if valid_cands else best_root
            else:
                matched_root = best_root if (self.use_roots and best_r_cos > 0.22) else None

            raw_conf = (
                0.5 * float(np.clip((best_w_cos - self.tau_word_cos) / max(1e-4, 1.0 - self.tau_word_cos) * 0.5 + 0.5, 0.5, 1.0))
                + 0.5 * evt_p
            )
            return {
                "decision": "ABUSIVE",
                "word": best_word,
                "matched_root": matched_root,
                "confidence": round(float(np.clip(raw_conf, 0.0, 1.0)), 4),
                "margin_score": round(float(best_w_cos - self.tau_word_cos), 4),
                "span_sec": span_sec,
            }

        if root_pass or (cone_pass and best_r_cos >= 0.25):
            margin = max(
                best_r_cos - self.tau_root_unseen if self.use_roots else -1.0,
                best_w_cos - self.tau_open_cone,
            )
            conf = float(np.clip(0.55 + 0.40 * max(0.0, margin) / 0.45, 0.5, 0.95))
            return {
                "decision": "SUSPECTED_UNSEEN",
                "word": None,
                "matched_root": best_root if self.use_roots else None,
                "confidence": round(conf, 4),
                "margin_score": round(float(margin), 4),
                "span_sec": span_sec,
            }

        neg_margin = min(
            best_w_cos - self.tau_word_cos,
            (best_r_cos - self.tau_root_unseen) if self.use_roots else 0.0,
        )
        non_conf = float(np.clip(1.0 - max(best_w_cos, best_r_cos if self.use_roots else 0.0) * 0.5, 0.5, 0.99))
        return {
            "decision": "NON_ABUSIVE",
            "word": None,
            "matched_root": None,
            "confidence": round(non_conf, 4),
            "margin_score": round(float(neg_margin), 4),
            "span_sec": None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_word_cos": self.tau_word_cos,
            "tau_evt": self.tau_evt,
            "tau_root_unseen": self.tau_root_unseen,
            "tau_open_cone": self.tau_open_cone,
            "use_evt": self.use_evt,
            "use_roots": self.use_roots,
            "global_weibull": list(self.global_weibull) if self.global_weibull else None,
            "class_weibulls": {str(k): list(v) for k, v in self.class_weibulls.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EVTTriStateCalibrator":
        gw = tuple(data["global_weibull"]) if data.get("global_weibull") else None
        cw = {int(k): tuple(v) for k, v in data.get("class_weibulls", {}).items()}
        return cls(
            tau_word_cos=data["tau_word_cos"],
            tau_evt=data["tau_evt"],
            tau_root_unseen=data["tau_root_unseen"],
            tau_open_cone=data["tau_open_cone"],
            use_evt=data["use_evt"],
            use_roots=data["use_roots"],
            global_weibull=gw,
            class_weibulls=cw,
        )
