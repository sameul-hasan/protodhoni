"""Generate 300-DPI PNG & vector PDF publication figures for the ProtoDhoni Q2 journal manuscript.

Usage:
    python paper/generate_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
ANALYSIS = WORK / "analysis"
FIG_DIR = WORK / "paper_assets" / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 300,
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gabor_filters() -> None:
    data = json.loads((ANALYSIS / "gabor_params.json").read_text())
    init_fc = np.array(data["init_f_c_hz"])
    learn_fc = np.array(data["learned_f_c_hz"])
    init_bw = np.array(data["init_sigma_ms"])
    learn_bw = np.array(data["learned_sigma_ms"])
    idx = np.arange(len(init_fc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(idx, init_fc, "--", label="Mel Initial f_c", color="#64748b", linewidth=1.6)
    ax1.scatter(idx, learn_fc, s=18, label="Learned Gabor f_c", color="#0f766e", alpha=0.9)
    ax1.set_title("(a) Parametric Center Frequencies (Hz)")
    ax1.set_xlabel("Filter Index (Mel-Ordered Init)")
    ax1.set_ylabel("Center Frequency (Hz)")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(idx, init_bw, "--", label="Initial sigma (ms)", color="#64748b", linewidth=1.6)
    ax2.scatter(idx, learn_bw, s=18, label="Learned Gabor sigma (ms)", color="#b45309", alpha=0.9)
    ax2.set_title("(b) Temporal Envelope Width (ms)")
    ax2.set_xlabel("Filter Index")
    ax2.set_ylabel("Gaussian sigma (ms)")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    save_fig(fig, "fig1_gabor_filters")


def plot_snr_robustness() -> None:
    snr = json.loads((ANALYSIS / "snr_stress_report.json").read_text())
    labels = [str(pt["snr_db"]) for pt in snr["gabor_full_mil"]]
    x = np.arange(len(labels))

    g_acc = [pt["closed_seen_word_accuracy"] * 100 for pt in snr["gabor_full_mil"]]
    l_acc = [pt["closed_seen_word_accuracy"] * 100 for pt in snr["logmel_ablation"]]
    g_unseen = [pt["unseen_related_flagged_recall"] * 100 for pt in snr["gabor_full_mil"]]
    l_unseen = [pt["unseen_related_flagged_recall"] * 100 for pt in snr["logmel_ablation"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(x, g_acc, "o-", label="ProtoDhoni (Parametric Gabor)", color="#0f766e", linewidth=2)
    ax1.plot(x, l_acc, "s--", label="Ablation (Fixed Log-Mel)", color="#dc2626", linewidth=2)
    if "gabor_hardened" in snr:
        h_acc = [pt["closed_seen_word_accuracy"] * 100 for pt in snr["gabor_hardened"]]
        ax1.plot(x, h_acc, "^-", label="ProtoDhoni (Multi-SNR + FLEURS Hardened)", color="#2563eb", linewidth=2)
    ax1.set_xticks(x, labels)
    ax1.set_title("(a) Seen Word Accuracy vs. SNR")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(x, g_unseen, "o-", label="ProtoDhoni (Parametric Gabor)", color="#0f766e", linewidth=2)
    ax2.plot(x, l_unseen, "s--", label="Ablation (Fixed Log-Mel)", color="#dc2626", linewidth=2)
    if "gabor_hardened" in snr:
        h_unseen = [pt["unseen_related_flagged_recall"] * 100 for pt in snr["gabor_hardened"]]
        ax2.plot(x, h_unseen, "^-", label="ProtoDhoni (Multi-SNR + FLEURS Hardened)", color="#2563eb", linewidth=2)
    ax2.set_xticks(x, labels)
    ax2.set_title("(b) Unseen Root-Sharing Recall vs. SNR")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("Flagged Recall (%)")
    ax2.set_ylim(0, 60)
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    save_fig(fig, "fig2_snr_robustness")


def plot_fairness() -> None:
    fair = json.loads((ANALYSIS / "fairness_report.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Panel A: Gender & Dhaka vs Non-Dhaka
    groups = [
        ("Male", fair["by_gender"].get("Male", {})),
        ("Female", fair["by_gender"].get("Female", {})),
        ("Dhaka", fair["by_dhaka_vs_non_dhaka"].get("Dhaka", {})),
        ("Non-Dhaka", fair["by_dhaka_vs_non_dhaka"].get("Non-Dhaka", {})),
    ]
    g_names = [g[0] for g in groups]
    gx = np.arange(len(g_names))
    w = 0.35
    seen_vals = [(g[1].get("closed_seen_word_accuracy") or 0) * 100 for g in groups]
    close_vals = [(g[1].get("close_word_rejection_rate") or 0) * 100 for g in groups]
    ax1.bar(gx - w / 2, seen_vals, w, label="Seen Word Acc (%)", color="#0f766e")
    ax1.bar(gx + w / 2, close_vals, w, label="Close-Word Reject (%)", color="#2563eb")
    ax1.set_xticks(gx, g_names)
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) 5-Fold OOF Gender & Region Fairness")
    ax1.set_ylabel("Percentage (%)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    # Panel B: Top districts (>= 50 clips with valid seen_acc)
    dists = [(d, m) for d, m in fair["by_district_min50"].items() if m.get("closed_seen_word_accuracy") is not None][:10]
    d_names = [d for d, _ in dists]
    d_vals = [m["closed_seen_word_accuracy"] * 100 for _, m in dists]
    dx = np.arange(len(d_names))
    ax2.barh(dx, d_vals, color="#0284c7")
    ax2.set_yticks(dx, d_names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_title("(b) Seen Word Accuracy by Dialect District (n>=50)")
    ax2.set_xlabel("Accuracy (%)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_fairness_dialect_gender")


def plot_hypersphere_geometry() -> None:
    d = np.load(ANALYSIS / "interpretability_data.npz")
    z = d["z_word"]
    groups = d["unseen_group"]

    # PCA(32) -> t-SNE(2D)
    z_pca = PCA(n_components=min(32, z.shape[1]), random_state=42).fit_transform(z)
    coords = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(z_pca)

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    styles = [
        ("seen", "Seen Abusive (92 words)", "#0f766e", "o", 14, 0.45),
        ("close_word", "Close Non-Abusive (40 words)", "#2563eb", "^", 24, 0.75),
        ("unseen_related", "Unseen Root-Related (15 words)", "#d97706", "D", 24, 0.85),
        ("unseen_unrelated", "Unseen Unrelated (5 words)", "#dc2626", "X", 28, 0.85),
    ]
    for key, label, color, marker, sz, alpha in styles:
        m = groups == key
        if m.any():
            ax.scatter(coords[m, 0], coords[m, 1], label=label, c=color, marker=marker, s=sz, alpha=alpha, edgecolors="none")

    ax.set_title("t-SNE Projection of Fold 0 Word Hypersphere Embeddings (z_word)")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_fig(fig, "fig4_hypersphere_geometry")


def main() -> None:
    plot_gabor_filters()
    plot_snr_robustness()
    plot_fairness()
    plot_hypersphere_geometry()
    print(f"Generated 4 figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
